"""Оркестратор цикла: один цикл за раз, шаги по порядку из docs/spec.md, «Оркестратор цикла»."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .agents.filter import run_filter
from .agents.memory_agent import run_memory_agent
from .agents.responder import run_responder
from .agents.summarizer import run_summarizer
from .config import Settings
from .cyclelog import CycleLog, msg_ref, quote
from .llm import LLM
from .memory.long_term import LongTermMemory
from .memory.short_term import ShortTermMemory
from .models import Message, ResponderResult, StepFailed, Trigger, TriggerKind
from .storage import Store

log = logging.getLogger("tgbot")


class ChatPort(Protocol):
    """Куда бот пишет. В проде Telegram, в тестах фейк."""

    async def answer(self, reply_to: str, text: str) -> Message: ...
    async def message(self, text: str) -> Message: ...
    async def react(self, msg_id: str, emoji: str) -> None: ...


def plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        stm: ShortTermMemory,
        ltm: LongTermMemory,
        llm: LLM,
        chat: ChatPort,
        bot_name: str,
        logs_dir: Path,
    ):
        self.s = settings
        self.store = store
        self.stm = stm
        self.ltm = ltm
        self.llm = llm
        self.chat = chat
        self.bot_name = bot_name
        self.logs_dir = logs_dir
        self._running = False
        self._pending: Trigger | None = None
        self._task: asyncio.Task | None = None

    # ── вход от триггеров ──

    def fire(self, trigger: Trigger) -> None:
        """Пока цикл идёт, новые триггеры склеиваются в один флаг перезапуска."""
        if self._running:
            self._pending = self._merge(self._pending, trigger)
            return
        self._running = True
        self._task = asyncio.get_running_loop().create_task(self._loop(trigger))

    @staticmethod
    def _merge(old: Trigger | None, new: Trigger) -> Trigger:
        if old is None:
            return new
        # пинг важнее остального; цепочка начинается с самого раннего сообщения
        kind = TriggerKind.PING if TriggerKind.PING in (old.kind, new.kind) else new.kind
        return replace(
            new,
            kind=kind,
            chain_start_id=old.chain_start_id or new.chain_start_id,
            chain_len=old.chain_len + new.chain_len,
        )

    async def wait_idle(self) -> None:
        while self._task is not None and not self._task.done():
            await self._task

    async def _loop(self, trigger: Trigger) -> None:
        try:
            while True:
                try:
                    await self.run_cycle(trigger)
                except Exception:
                    log.exception("цикл упал целиком")
                if self._pending is None:
                    break
                trigger, self._pending = self._pending, None
        finally:
            self._running = False

    # ── цикл ──

    async def run_cycle(self, trigger: Trigger) -> str:
        n = int(self.store.get_state("cycle_n", 0)) + 1
        self.store.set_state("cycle_n", n)
        clog = CycleLog(n, trigger, self.logs_dir, logging.getLogger("tgbot.cycles"))

        messages = self.stm.current_messages()
        new_ids = self._new_ids()
        summary = self.stm.summary

        # 3. Фильтр
        try:
            flt, call = await run_filter(
                self.llm, self.s.cheap_model, trigger, summary, messages, new_ids,
                self.bot_name, self.store.participants(),
            )
            clog.calls(call)
        except StepFailed as e:
            clog.calls(*e.calls)
            clog.error("фильтр", e.reason + " · молчим")
            return clog.finish()
        passed = flt.decision == "pass"
        if not passed and not flt.memory_flag:
            # skip занимает две строки: заголовок и фильтр с причиной
            clog.step("фильтр", f"молчим · {quote(flt.reason)}")
        else:
            clog.step(
                "фильтр",
                f"{'дальше' if passed else 'молчим'} · память: {'да' if flt.memory_flag else 'нет'}",
                quote(flt.reason),
            )

        # 4. Агент-память (по флагу фильтра или страховке)
        safety = self.stm.safety_reason()
        memory_ran = False
        if flt.memory_flag or safety:
            memory_ran = True
            try:
                mem, call = await run_memory_agent(
                    self.llm, self.s.cheap_model, summary, messages, self.bot_name
                )
                clog.calls(call)
                desc = self.stm.apply(mem, trigger.chain_start_id)
                more = [f"страховка: {safety}"] if safety and not flt.memory_flag else []
                clog.step("агент-память", desc, *more)
            except StepFailed as e:
                clog.calls(*e.calls)
                clog.error("агент-память", e.reason + " · оставили старую сводку")

        # 5. skip
        if not passed:
            return clog.finish(compact=not memory_ran)

        messages = self.stm.current_messages()
        summary = self.stm.summary

        # 6. Поиск
        query = "\n".join([m.text for m in messages] + [t.title for t in summary])
        facts = await asyncio.to_thread(self.ltm.search, query, self.s.search_k)
        clog.step("поиск", self._facts_line(facts))
        clog.data("search", {"query": query, "found": [{"id": f.id, "text": f.text} for f in facts]})

        # 7. Саммарайзер
        try:
            summ, call = await run_summarizer(
                self.llm, self.s.cheap_model, summary, messages, facts, flt.reason, self.bot_name
            )
            clog.calls(call)
        except StepFailed as e:
            clog.calls(*e.calls)
            clog.error("саммарайзер", e.reason + " · молчим")
            return clog.finish()
        clog.step("саммарайзер", quote(summ.situation))

        # 8. Ответчик
        key = [m for i in summ.key_messages if (m := self.store.get_message(i))]
        recent = self.store.last_messages(self.s.recent_for_responder)
        try:
            res, call, notes = await run_responder(
                self.llm, self.s.responder_model, summ, key, recent, self.bot_name
            )
            clog.calls(call)
        except StepFailed as e:
            clog.calls(*e.calls)
            clog.error("ответчик", e.reason + " · молчим")
            return clog.finish()
        clog.step("ответчик", *self._action_lines(res), *[f"поправка: {x}" for x in notes])

        # 9. Действие в Telegram, затем «запомнить»
        await self._act(res, clog)
        await self._remember(res, clog)
        return clog.finish()

    def _new_ids(self) -> set[str]:
        """Сообщения, пришедшие с прошлого цикла."""
        last = self.store.get_state("last_seen_id")
        fresh = self.store.messages_from(last)
        if last is not None:
            fresh = fresh[1:]
        if fresh:
            self.store.set_state("last_seen_id", fresh[-1].id)
        return {m.id for m in fresh}

    @staticmethod
    def _facts_line(facts) -> str:
        if not facts:
            return "ничего не найдено"
        shown = ", ".join(quote(f.text, 40) for f in facts[:2])
        rest = f", +{len(facts) - 2}" if len(facts) > 2 else ""
        return f"{len(facts)} {plural(len(facts), 'факт', 'факта', 'фактов')}: {shown}{rest}"

    def _action_lines(self, res: ResponderResult) -> list[str]:
        target = self.store.get_message(res.reply_to) if res.reply_to else None
        ref = f" → {msg_ref(target)}" if target else ""
        if res.action == "answer":
            return [f"answer{ref}", quote(res.text or "")]
        if res.action == "message":
            return ["message", quote(res.text or "")]
        if res.action == "react":
            return [f"react {res.emoji}{ref}"]
        return ["silent"]

    async def _act(self, res: ResponderResult, clog: CycleLog) -> None:
        try:
            sent = None
            if res.action == "answer":
                sent = await self.chat.answer(res.reply_to, res.text)
            elif res.action == "message":
                sent = await self.chat.message(res.text)
            elif res.action == "react":
                await self.chat.react(res.reply_to, res.emoji)
            if sent is not None:
                self.store.add_message(sent)
        except Exception as e:  # ошибка отправки: в лог, без повтора
            clog.error("отправка", f"{type(e).__name__}: {e}")

    async def _remember(self, res: ResponderResult, clog: CycleLog) -> None:
        lines: list[str] = []
        for op in res.remember:
            try:
                if op.op == "add":
                    fact, dup = await asyncio.to_thread(self.ltm.add, op.text)
                    lines.append(f"+ {quote(fact.text)}")
                    if dup:
                        lines.append(f"  похоже на уже известное: {quote(dup.text)} ({dup.id})")
                elif op.op == "update":
                    fact = await asyncio.to_thread(self.ltm.update, op.id, op.text)
                    lines.append(f"~ {op.id} {quote(op.text)}" if fact else f"~ {op.id} не найден")
                elif op.op == "delete":
                    old = self.ltm.get(op.id)
                    ok = await asyncio.to_thread(self.ltm.delete, op.id)
                    lines.append(f"− {quote(old.text)}" if ok and old else f"− {op.id} не найден")
            except Exception as e:
                lines.append(f"ОШИБКА · {op.op}: {type(e).__name__}: {e}")
        if lines:
            clog.step("запомнить", *lines)
