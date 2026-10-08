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
from .models import Fact, Message, StepFailed, Trigger, TriggerKind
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
                mem, call, mem_notes = await run_memory_agent(
                    self.llm, self.s.cheap_model, summary, messages, self.bot_name
                )
                clog.calls(call)
                desc = self.stm.apply(mem, trigger.chain_start_id) if mem is not None else "ничего не делаем"
                more = [f"страховка: {safety}"] if safety and not flt.memory_flag else []
                clog.step("агент-память", desc, *more, *[f"поправка: {x}" for x in mem_notes])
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

        # 8–9. Ответчик: каждый тулл выполняется сразу (в чат или в долгую память)
        key = [m for i in summ.key_messages if (m := self.store.get_message(i))]
        recent = self.store.last_messages(self.s.recent_for_responder)
        tools = _ChainTools(self)
        try:
            run = await run_responder(
                self.llm, self.s.responder_model, summ, key, recent, self.bot_name, tools
            )
            clog.calls(*run.calls)
            tools.write(clog)
        except StepFailed as e:
            clog.calls(*e.calls)
            tools.write(clog, failed=e.reason)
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


class _ChainTools:
    """Исполнитель туллов ответчика: действие сразу в чат или в долгую память, строки читаемого лога
    копятся в порядке выполнения (docs/agents/responder.md, «Читаемый лог»)."""

    def __init__(self, orch: Orchestrator):
        self.o = orch
        self.lines: list[tuple[str, str]] = []  # (шаг, строка)
        self.chat_actions = 0

    def _ref(self, msg_id: str) -> str:
        m = self.o.store.get_message(msg_id)
        return f" → {msg_ref(m)}" if m else f" → {msg_id}"

    def _send_error(self, what: str, e: Exception) -> None:
        self.lines.append(("отправка", f"ОШИБКА · {what}: {type(e).__name__}: {e}"))

    async def answer(self, reply_to: str, text: str) -> Message:
        ref = self._ref(reply_to)
        try:
            sent = await self.o.chat.answer(reply_to, text)
        except Exception as e:
            self._send_error("answer", e)
            raise
        self.o.store.add_message(sent)
        self.chat_actions += 1
        self.lines += [("ответчик", f"answer{ref}"), ("ответчик", quote(text))]
        return sent

    async def message(self, text: str) -> Message:
        try:
            sent = await self.o.chat.message(text)
        except Exception as e:
            self._send_error("message", e)
            raise
        self.o.store.add_message(sent)
        self.chat_actions += 1
        self.lines += [("ответчик", "message"), ("ответчик", quote(text))]
        return sent

    async def react(self, message_id: str, emoji: str) -> None:
        try:
            await self.o.chat.react(message_id, emoji)
        except Exception as e:
            self._send_error("react", e)
            raise
        self.chat_actions += 1
        self.lines.append(("ответчик", f"react {emoji}{self._ref(message_id)}"))

    async def remember_add(self, text: str) -> tuple[Fact, Fact | None]:
        fact, dup = await self._mem("add", self.o.ltm.add, text)
        self.lines.append(("запомнить", f"+ {quote(fact.text)}"))
        if dup:
            self.lines.append(("запомнить", f"  похоже на уже известное: {quote(dup.text)} ({dup.id})"))
        return fact, dup

    async def remember_update(self, id: str, text: str) -> Fact | None:
        fact = await self._mem("update", self.o.ltm.update, id, text)
        self.lines.append(("запомнить", f"~ {id} {quote(text)}" if fact else f"~ {id} не найден"))
        return fact

    async def remember_delete(self, id: str) -> bool:
        old = self.o.ltm.get(id)
        ok = await self._mem("delete", self.o.ltm.delete, id)
        self.lines.append(("запомнить", f"− {quote(old.text)}" if ok and old else f"− {id} не найден"))
        return ok

    async def _mem(self, op: str, fn, *args):
        try:
            return await asyncio.to_thread(fn, *args)
        except Exception as e:
            self.lines.append(("запомнить", f"ОШИБКА · {op}: {type(e).__name__}: {e}"))
            raise

    def note(self, text: str) -> None:
        self.lines.append(("ответчик", f"поправка: {text}"))

    def write(self, clog: CycleLog, failed: str | None = None) -> None:
        """Строки подряд с одним шагом склеиваются под одно имя."""
        lines = list(self.lines)
        if failed is None and not self.chat_actions:
            lines.insert(0, ("ответчик", "молчим"))
        groups: list[tuple[str, list[str]]] = []
        for step, line in lines:
            if groups and groups[-1][0] == step:
                groups[-1][1].append(line)
            else:
                groups.append((step, [line]))
        for step, group in groups:
            clog.step(step, *group)
        if failed is not None:  # провал посреди цепочки: выполненное остаётся, ошибка отдельной строкой
            clog.error("ответчик", failed + ("" if self.chat_actions else " · молчим"))
