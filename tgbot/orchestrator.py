"""Оркестратор цикла: один цикл за раз, шаги по порядку из docs/spec.md, «Оркестратор цикла»."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .agents.filter import run_filter
from .agents.memory_agent import run_memory_agent
from .agents.queries import run_queries
from .agents.responder import run_responder
from .config import Settings
from .cyclelog import CycleLog, msg_ref, quote
from .events import (
    BotAction, ChatMessage, ContextReady, CycleFinished, CycleStarted, FactsFound, FilterDecided,
    MemoryShifted, StepDone, StepStarted, emit,
)
from .llm import LLM
from .memory.long_term import LongTermMemory
from .memory.short_term import ShortTermMemory
from .models import Fact, Message, StepFailed, Trigger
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
        logs_dir: Path,
    ):
        self.s = settings
        self.store = store
        self.stm = stm
        self.ltm = ltm
        self.llm = llm
        self.chat = chat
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
        # вид — последнего триггера; цепочка начинается с самого раннего сообщения
        return replace(
            new,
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
        emit(CycleStarted(n, trigger))
        tools = _Actions(self, n)

        def finish(compact: bool = False) -> str:
            block = clog.finish(compact=compact)
            calls = clog.all_calls
            emit(CycleFinished(
                n, clog.elapsed, sum(c.tokens for c in calls), sum(c.cost_usd or 0 for c in calls),
                answered=tools.chat_actions > 0, calls=calls,
            ))
            return block

        def started(step: str, model: str) -> None:
            emit(StepStarted(n, step, model))

        def done(step: str, calls: list, error: str | None = None) -> None:
            clog.calls(*calls)
            emit(StepDone(n, step, list(calls), error))

        new_ids = self._new_ids()

        # 3. Агент-память: только когда сработал порог (много сообщений или много токенов)
        reason = self.stm.memory_reason()
        if reason:
            started("memory", self.s.memory_model)
            try:
                mem, call = await run_memory_agent(
                    self.llm, self.s.memory_model, self.stm.summary, self.stm.current_messages(),
                    self.s.memory_keep_messages, self.s.memory_max_words,
                )
                done("memory", [call])
                desc = self.stm.apply(mem, trigger.chain_start_id)
                clog.step("агент-память", desc, f"повод: {reason}")
                emit(MemoryShifted(n, reason, desc))
            except StepFailed as e:
                done("memory", e.calls, e.reason)
                clog.error("агент-память", e.reason + " · разговор не сокращён")
        messages = self.stm.current_messages()
        emit(ContextReady(n, messages, new_ids, self.stm.summary))

        # 4. Фильтр
        started("filter", self.s.filter_model)
        try:
            flt, call = await run_filter(self.llm, self.s.filter_model, messages, new_ids)
            done("filter", [call])
        except StepFailed as e:
            done("filter", e.calls, e.reason)
            clog.error("фильтр", e.reason + " · молчим")
            return finish()
        passed = flt.decision == "pass"
        clog.step("фильтр", "дальше" if passed else "молчим")
        emit(FilterDecided(n, passed))

        # 5. skip: без агента-памяти цикл занимает две строки, заголовок и фильтр
        if not passed:
            return finish(compact=not reason)

        # 6. Агент-запросы: что искать в долгой памяти
        queries: list[str] = []
        started("queries", self.s.queries_model)
        try:
            queries, call = await run_queries(
                self.llm, self.s.queries_model, messages, new_ids, self.s.queries_max
            )
            done("queries", [call])
            clog.step("запросы", self._queries_line(queries))
        except StepFailed as e:
            done("queries", e.calls, e.reason)
            clog.error("запросы", e.reason + " · ищем по тексту разговора")
        per_query = self.s.search_per_query_k
        if not queries:  # запасной вариант: один запрос по тексту разговора, ему весь лимит фактов
            queries, per_query = ["\n".join(m.text for m in messages)], self.s.search_k

        # 7. Поиск: по каждому запросу отдельно, без повторов
        facts = await asyncio.to_thread(self._search, queries, per_query)
        clog.step("поиск", self._facts_line(facts))
        clog.data("search", {"queries": queries, "found": [{"id": f.id, "text": f.text} for f in facts]})
        emit(FactsFound(n, queries, facts))

        # 8. Ответчик: один вызов модели, действия выполняются по порядку (в чат или в долгую память)
        started("responder", self.s.responder_model)
        try:
            run = await run_responder(
                self.llm, self.s.responder_model, self.stm.summary, facts, messages, new_ids, tools
            )
            done("responder", run.calls)
            tools.write(clog)
        except StepFailed as e:
            done("responder", e.calls, e.reason)
            tools.write(clog, failed=e.reason)
        return finish()

    def _new_ids(self) -> set[str]:
        """Сообщения людей, пришедшие с прошлого цикла (необработанные). Сообщения бота сюда не входят:
        они пишутся в журнал после этого вызова, и иначе следующий цикл принял бы их за новые."""
        last = self.store.get_state("last_seen_id")
        fresh = self.store.messages_from(last)
        if last is not None:
            fresh = fresh[1:]
        if fresh:
            self.store.set_state("last_seen_id", fresh[-1].id)
        return {m.id for m in fresh if not m.is_bot}

    def _search(self, queries: list[str], per_query: int) -> list[Fact]:
        found: dict[str, Fact] = {}
        for q in queries:
            for f in self.ltm.search(q, per_query):
                found.setdefault(f.id, f)
        return list(found.values())[: self.s.search_k]

    @staticmethod
    def _queries_line(queries: list[str]) -> str:
        if not queries:
            return "нечего искать"
        shown = ", ".join(quote(q, 40) for q in queries[:3])
        return shown + (f", +{len(queries) - 3}" if len(queries) > 3 else "")

    @staticmethod
    def _facts_line(facts) -> str:
        if not facts:
            return "ничего не найдено"
        shown = ", ".join(quote(f.text, 40) for f in facts[:2])
        rest = f", +{len(facts) - 2}" if len(facts) > 2 else ""
        return f"{len(facts)} {plural(len(facts), 'факт', 'факта', 'фактов')}: {shown}{rest}"


class _Actions:
    """Исполнитель действий ответчика: действие сразу в чат или в долгую память, строки читаемого лога
    копятся в порядке выполнения (docs/agents/responder.md, «Читаемый лог»). Каждое действие уходит
    и в панель событием BotAction."""

    def __init__(self, orch: Orchestrator, n: int):
        self.o = orch
        self.n = n
        self.lines: list[tuple[str, str]] = []  # (шаг, строка)
        self.chat_actions = 0

    def _ref(self, msg_id: str) -> str:
        m = self.o.store.get_message(msg_id)
        return f" → {msg_ref(m)}" if m else f" → {msg_id}"

    def _send_error(self, what: str, e: Exception) -> None:
        self.lines.append(("отправка", f"ОШИБКА · {what}: {type(e).__name__}: {e}"))
        emit(BotAction(self.n, "error", f"{what} не отправилось: {type(e).__name__}: {e}"))

    def _sent(self, sent: Message, text: str, kind: str, target_id: str | None) -> None:
        self.o.store.add_message(sent)
        self.chat_actions += 1
        emit(ChatMessage(sent))
        emit(BotAction(self.n, kind, text, self.o.store.get_message(target_id) if target_id else None))

    async def answer(self, reply_to: str, text: str) -> Message:
        ref = self._ref(reply_to)
        try:
            sent = await self.o.chat.answer(reply_to, text)
        except Exception as e:
            self._send_error("answer", e)
            raise
        self._sent(sent, text, "answer", reply_to)
        self.lines += [("ответчик", f"answer{ref}"), ("ответчик", quote(text))]
        return sent

    async def message(self, text: str) -> Message:
        try:
            sent = await self.o.chat.message(text)
        except Exception as e:
            self._send_error("message", e)
            raise
        self._sent(sent, text, "message", None)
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
        emit(BotAction(self.n, "react", emoji, self.o.store.get_message(message_id)))

    async def remember_add(self, text: str) -> Fact:
        """Очень похожий известный факт не дублируется: его текст заменяется новым."""
        fact, old = await self._mem("add", self.o.ltm.upsert, text)
        if old is None:
            self.lines.append(("запомнить", f"+ {quote(fact.text)}"))
        else:
            self.lines.append(("запомнить", f"~ {fact.id} {quote(fact.text)} (было {quote(old.text)})"))
        emit(BotAction(self.n, "remember", f"«{fact.text}»" + (f" (было «{old.text}»)" if old else "")))
        return fact

    async def remember_update(self, id: str, text: str) -> Fact | None:
        fact = await self._mem("update", self.o.ltm.update, id, text)
        self.lines.append(("запомнить", f"~ {id} {quote(text)}" if fact else f"~ {id} не найден"))
        if fact:
            emit(BotAction(self.n, "remember", f"исправил «{text}»"))
        return fact

    async def remember_delete(self, id: str) -> bool:
        old = self.o.ltm.get(id)
        ok = await self._mem("delete", self.o.ltm.delete, id)
        self.lines.append(("запомнить", f"− {quote(old.text)}" if ok and old else f"− {id} не найден"))
        if ok and old:
            emit(BotAction(self.n, "remember", f"удалил «{old.text}»"))
        return ok

    async def _mem(self, op: str, fn, *args):
        try:
            return await asyncio.to_thread(fn, *args)
        except Exception as e:
            self.lines.append(("запомнить", f"ОШИБКА · {op}: {type(e).__name__}: {e}"))
            emit(BotAction(self.n, "error", f"память: {op} не записалось: {type(e).__name__}: {e}"))
            raise

    def note(self, text: str) -> None:
        self.lines.append(("ответчик", f"поправка: {text}"))
        emit(BotAction(self.n, "skipped", text))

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
