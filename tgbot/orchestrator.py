"""Оркестратор цикла: один цикл за раз, шаги по порядку из docs/spec.md, «Оркестратор цикла»."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .agents.chronicler import ChronicleResult, run_chronicler
from .agents.filter import run_filter
from .agents.chat_memory import run_chat_memory
from .agents.associations import run_associations
from .agents.responder import run_responder
from .agents.vision import described, run_vision
from .config import Settings
from .cyclelog import CycleLog, msg_ref, quote
from .events import (
    BotAction, ChatMessage, ContextReady, CycleFinished, CycleStarted, FactChanged, FactsFound, FilterDecided,
    MemoryShifted, PhotoSeen, StepDone, StepStarted, emit,
)
from .llm import LLM
from .memory.world import WorldMemory
from .memory.short_term import ShortTermMemory
from .models import Fact, Message, StepFailed, Trigger
from .storage import Store

log = logging.getLogger("tgbot")


class ChatPort(Protocol):
    """Куда бот пишет. В проде Telegram, в тестах фейк."""

    async def answer(self, reply_to: str, text: str) -> Message: ...
    async def message(self, text: str) -> Message: ...
    async def react(self, msg_id: str, emoji: str) -> None: ...
    async def typing(self) -> None:
        """Статус «печатает…» в чате (гаснет сам через несколько секунд)."""

    async def photo(self, file_id: str) -> bytes:
        """Файл фото из чата (для шага «зрение»)."""


TYPING_EVERY_S = 4.0  # Telegram держит «печатает…» около 5 с: обновляем чуть чаще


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
        world_memory: WorldMemory,
        llm: LLM,
        chat: ChatPort,
        logs_dir: Path,
    ):
        self.s = settings
        self.store = store
        self.stm = stm
        self.world_memory = world_memory
        self.llm = llm
        self.chat = chat
        self.logs_dir = logs_dir
        self._running = False
        self._pending: Trigger | None = None
        self._task: asyncio.Task | None = None
        self._typing: asyncio.Task | None = None  # «печатает…», пока ответчик думает
        self._memory: asyncio.Task | None = None  # агент памяти о чате: работает в фоне, не больше одного
        self._cycles: set[asyncio.Task] = set()  # циклы, которые ещё не закрыты (ждут агента памяти о чате)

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
        """Ждёт, пока закончатся все циклы, вместе с агентом памяти о чате в фоне."""
        while tasks := [t for t in (self._task, *self._cycles) if t is not None and not t.done()]:
            await asyncio.wait(tasks)

    async def _loop(self, trigger: Trigger) -> None:
        """Циклы по одному. Следующий начинается, когда пайплайн прошлого закончил: агента памяти о чате
        не ждём, прошлый цикл закроется сам, когда тот допишет память."""
        try:
            while True:
                released = asyncio.Event()
                cycle = asyncio.get_running_loop().create_task(self._guarded(trigger, released))
                self._cycles.add(cycle)
                cycle.add_done_callback(self._cycles.discard)
                await released.wait()
                if self._pending is None:
                    break
                trigger, self._pending = self._pending, None
        finally:
            self._running = False

    async def _guarded(self, trigger: Trigger, released: asyncio.Event) -> None:
        try:
            await self.run_cycle(trigger, released)
        except Exception:
            log.exception("цикл упал целиком")
        finally:
            released.set()

    # ── цикл ──

    async def run_cycle(self, trigger: Trigger, released: asyncio.Event | None = None) -> str:
        """Один цикл. released взводится, когда пайплайн закончил и можно начинать следующий цикл; агент
        памяти о чате к этому моменту может ещё работать, цикл закрывается (логи, «итого») вместе с ним."""
        n = int(self.store.get_state("cycle_n", 0)) + 1
        self.store.set_state("cycle_n", n)
        clog = CycleLog(n, trigger, self.logs_dir, logging.getLogger("tgbot.cycles"))
        emit(CycleStarted(n, trigger))
        tools = _Actions(self, n)
        new_ids = self._new_ids()

        # Зрение: фото из новых сообщений описываются словами до всех остальных шагов
        saw = await self._see(n, clog)

        # 3. Что видят агенты этого цикла: разговор и память о чате как есть, до сокращения. Снимок берётся
        # до запуска агента памяти о чате, поэтому его результат на этот цикл не влияет
        messages, summary = self.stm.current_messages(), self.stm.summary
        # Агент памяти о чате: только когда сработал порог (много сообщений или много токенов). Работает
        # в фоне, пайплайн его не ждёт. Пока прошлый запуск не закончил, новый не начинается
        busy = self._memory is not None and not self._memory.done()
        reason = None if busy else self.stm.memory_reason()
        memory: asyncio.Task | None = None
        if reason:
            memory = self._memory = asyncio.get_running_loop().create_task(
                self._shorten(n, clog, reason, messages, summary, trigger.chain_start_id)
            )
            await asyncio.sleep(0)  # запрос агента памяти о чате уходит первым
        emit(ContextReady(n, messages, new_ids, summary))

        try:
            compact = await self._pipeline(n, clog, tools, messages, summary, new_ids)
        finally:
            self._stop_typing()
            clog.freeze()  # время цикла — время пайплайна, без ожидания агента памяти о чате
            if released is not None:
                released.set()
        if memory is not None:
            await memory
        block = clog.finish(compact=compact and memory is None and not saw)
        calls = clog.all_calls
        emit(CycleFinished(
            n, clog.elapsed, sum(c.tokens for c in calls), sum(c.cost_usd or 0 for c in calls),
            answered=tools.chat_actions > 0, calls=calls,
        ))
        return block

    async def _see(self, n: int, clog: CycleLog) -> bool:
        """Зрение: каждое ещё не описанное фото в текущем разговоре описывается один раз — по картинке,
        памяти о чате и разговору на этот момент. Описание встаёт в текст сообщения на место «[фото]»,
        и дальше все агенты видят обычный текст. Кеша по картинке нет: то же фото в новом сообщении
        описывается заново. Не вышло (не скачалось, модель не ответила) — сообщение остаётся с «[фото]».
        Возвращает, было ли что описывать."""
        messages = self.stm.current_messages()
        photos = [m for m in messages if m.photo and not m.is_bot]
        if not photos:
            return False
        summary = self.stm.summary
        emit(StepStarted(n, "vision", self.s.vision_model))

        async def one(m: Message) -> tuple[str | None, list, str | None]:
            try:
                image = await self.chat.photo(m.photo)
            except Exception as e:
                return None, [], f"фото не скачалось: {type(e).__name__}: {e}"
            try:
                text, call = await run_vision(self.llm, self.s.vision_model, image, m, summary, messages)
            except StepFailed as e:
                return None, e.calls, e.reason
            return (text, [call], None) if text else (None, [call], "модель вернула пустое описание")

        results = await asyncio.gather(*(one(m) for m in photos))
        calls, errors, lines = [], [], []
        for m, (text, made, error) in zip(photos, results):
            calls += made
            self.store.photo_seen(m.id, described(m.text, text) if text else None)
            if text:
                lines.append(f"{m.author} {quote(text)}")
            else:
                errors.append(error)
                lines.append(f"ОШИБКА · {m.author}: {error} · осталось «[фото]»")
            emit(PhotoSeen(n, m, text, error))
        clog.calls(*calls)
        emit(StepDone(n, "vision", calls, "; ".join(errors) or None))
        clog.step("зрение", *lines)
        return True

    async def _shorten(
        self, n: int, clog: CycleLog, reason: str, before: list[Message], summary: str, chain_start_id: str | None
    ) -> None:
        """Агент памяти о чате: срезает старое из разговора и переписывает память о чате. Результат
        увидят следующие циклы. Строка в читаемом логе встаёт первой, когда бы агент ни закончил."""
        emit(StepStarted(n, "chat_memory", self.s.chat_memory_model))
        try:
            mem, call = await run_chat_memory(
                self.llm, self.s.chat_memory_model, summary, before,
                self.s.memory_keep_messages, self.s.memory_max_words,
            )
        except StepFailed as e:
            clog.calls(*e.calls)
            emit(StepDone(n, "chat_memory", list(e.calls), e.reason))
            clog.error("агент памяти о чате", e.reason + " · разговор не сокращён", top=True)
            return
        clog.calls(call)
        emit(StepDone(n, "chat_memory", [call]))
        desc = self.stm.apply(mem, chain_start_id)
        ids = [m.id for m in before]
        cut = ids.index(self.stm.pinned_id) if self.stm.pinned_id in ids else 0
        clog.step("агент памяти о чате", desc, f"повод: {reason}", top=True)
        emit(MemoryShifted(n, reason, desc, cut=cut, left=len(before) - cut, words=len(self.stm.summary.split())))

    async def _pipeline(
        self, n: int, clog: CycleLog, tools: _Actions, messages: list[Message], summary: str, new_ids: set[str]
    ) -> bool:
        """Фильтр → ассоциации → поиск → ответчик и летописец. Возвращает True, если фильтр выбрал skip
        (такой цикл в читаемом логе занимает две строки)."""

        def started(step: str, model: str) -> None:
            emit(StepStarted(n, step, model))

        def done(step: str, calls: list, error: str | None = None) -> None:
            clog.calls(*calls)
            emit(StepDone(n, step, list(calls), error))

        # 4. Фильтр: запускать ли цикл целиком (есть что ответить или что запомнить) или ждать новых сообщений
        started("filter", self.s.filter_model)
        try:
            flt, call = await run_filter(self.llm, self.s.filter_model, messages, new_ids)
            done("filter", [call])
        except StepFailed as e:
            done("filter", e.calls, e.reason)
            clog.error("фильтр", e.reason + " · молчим")
            return False
        passed = flt.decision == "pass"
        clog.step("фильтр", "дальше" if passed else "молчим")
        emit(FilterDecided(n, passed))

        # 5. skip: цикл окончен
        if not passed:
            return True
        self._start_typing()  # фильтр одобрил: в чате видно, что бот пишет, пока работают агенты

        # 6. Агент-ассоциаций: что искать в памяти о мире
        queries: list[str] = []
        started("associations", self.s.associations_model)
        try:
            queries, call = await run_associations(
                self.llm, self.s.associations_model, messages, new_ids, summary
            )
            done("associations", [call])
            clog.step("запросы", self._queries_line(queries))
        except StepFailed as e:
            done("associations", e.calls, e.reason)
            clog.error("запросы", e.reason + " · ищем только по авторам")

        # 7. Поиск: по каждому запросу отдельно, без повторов. Первыми — авторы новых сообщений: кто пишет,
        # должно быть известно ответчику и летописцу, даже если сообщение не о нём самом
        authors = self._authors(messages, new_ids)
        plan = [(a, self.s.search_per_query_k) for a in authors] + [(q, self.s.search_per_query_k) for q in queries if q not in authors]
        facts, tree = await asyncio.to_thread(self._search, plan)
        tree = [(f"автор: {q}" if i < len(authors) else q, fs) for i, (q, fs) in enumerate(tree)]  # для панели
        clog.step("поиск", self._facts_line(facts))
        clog.data("search", {
            "authors": authors, "queries": queries, "found": [{"id": f.id, "text": f.text} for f in facts],
            "by_query": [{"query": q, "found": [f.id for f in fs]} for q, fs in tree],
        })
        emit(FactsFound(n, [q for q, _ in plan], facts, tree))

        async def respond() -> str | None:
            """Ответчик: один вызов модели, действия в чате по порядку. Возвращает ошибку шага."""
            started("responder", self.s.responder_model)
            try:
                run = await run_responder(
                    self.llm, self.s.responder_model, summary, facts, messages, new_ids, tools
                )
            except StepFailed as e:
                done("responder", e.calls, e.reason)
                return e.reason
            finally:
                self._stop_typing()  # ответ отправлен или бот решил молчать — летописца не ждём
            done("responder", run.calls)
            return None

        async def chronicle() -> list[str]:
            """Летописец: что записать в память о мире, по найденным фактам. Возвращает строки читаемого лога."""
            started("chronicler", self.s.chronicler_model)
            try:
                result = await run_chronicler(self.llm, self.s.chronicler_model, facts, messages, new_ids, summary)
            except StepFailed as e:
                done("chronicler", e.calls, e.reason)
                return [f"ОШИБКА · {e.reason} · память не изменена"]
            done("chronicler", [result.call])
            return await write_facts(self.world_memory, n, result)

        # 8. Ответчик и летописец параллельно. Летописцу нужны новые сообщения людей: в перезапуске после
        # склеенных триггеров их может не быть
        jobs = {"responder": respond()}
        if new_ids:
            jobs["chronicler"] = chronicle()
        out = dict(zip(jobs, await asyncio.gather(*jobs.values())))
        if "responder" in out:
            tools.write(clog, failed=out["responder"])
        if "chronicler" in out:
            clog.step("летописец", *out["chronicler"])
        return False

    def _start_typing(self) -> None:
        self._stop_typing()
        self._typing = asyncio.get_running_loop().create_task(self._keep_typing())

    def _stop_typing(self) -> None:
        if self._typing is not None:
            self._typing.cancel()
            self._typing = None

    async def _keep_typing(self) -> None:
        """«Бот печатает…» в Telegram, пока его не остановят: статус гаснет сам, поэтому повторяем."""
        while True:
            try:
                await self.chat.typing()
            except Exception as e:  # статус — украшение: ошибка сети не должна мешать циклу
                log.warning(f"не удалось показать «печатает…»: {type(e).__name__}: {e}")
                return
            await asyncio.sleep(TYPING_EVERY_S)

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

    @staticmethod
    def _authors(messages: list[Message], new_ids: set[str]) -> list[str]:
        """Имена авторов необработанных сообщений, без повторов, в порядке появления."""
        return list(dict.fromkeys(m.author for m in messages if m.id in new_ids and not m.is_bot))

    def _search(self, plan: list[tuple[str, int]]) -> tuple[list[Fact], list[tuple[str, list[Fact]]]]:
        """По каждому запросу (запрос, сколько фактов) — факты без повторов (не больше search_k)
        и дерево: запрос → факты, которые он нашёл первым."""
        found: dict[str, Fact] = {}
        tree: list[tuple[str, list[Fact]]] = []
        for q, k in plan:
            new = []
            for f in self.world_memory.search(q, k):
                if f.id not in found and len(found) < self.s.search_k:
                    found[f.id] = f
                    new.append(f)
            tree.append((q, new))
        return list(found.values()), tree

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


async def write_facts(world_memory: WorldMemory, n: int, result: ChronicleResult) -> list[str]:
    """Изменения летописца в память о мире по порядку, строки читаемого лога. Каждое изменение уходит
    и в панель событием FactChanged (n — номер цикла)."""
    lines: list[str] = []
    for ch in result.changes:
        if ch.action == "skipped":
            lines.append(f"поправка: {ch.text}")
            emit(FactChanged(n, "skipped", ch.text))
            continue
        try:
            if ch.action == "add":  # очень похожий известный факт не дублируется: его текст заменяется новым
                fact, old = await asyncio.to_thread(world_memory.upsert, ch.text)
                if old is None:
                    lines.append(f"+ {quote(fact.text)}")
                    emit(FactChanged(n, "add", fact.text))
                elif old.text == fact.text:  # уже есть слово в слово: это не изменение
                    continue
                else:
                    lines.append(f"~ {quote(fact.text)} (было {quote(old.text)})")
                    emit(FactChanged(n, "update", fact.text, old=old.text))
            elif ch.action == "update":
                if ch.text == ch.fact.text:  # тот же текст: менять нечего
                    continue
                if await asyncio.to_thread(world_memory.update, ch.fact.id, ch.text):
                    lines.append(f"~ {quote(ch.text)} (было {quote(ch.fact.text)})")
                    emit(FactChanged(n, "update", ch.text, old=ch.fact.text))
                else:
                    lines.append(f"~ {ch.fact.id} не найден")
            elif await asyncio.to_thread(world_memory.delete, ch.fact.id):
                lines.append(f"− {quote(ch.fact.text)}")
                emit(FactChanged(n, "delete", ch.fact.text))
            else:
                lines.append(f"− {ch.fact.id} не найден")
        except Exception as e:
            lines.append(f"ОШИБКА · {ch.action}: {type(e).__name__}: {e}")
            emit(FactChanged(n, "error", f"{ch.action} не записалось: {type(e).__name__}: {e}"))
    return lines or ["ничего нового"]


class _Actions:
    """Исполнитель действий ответчика: действие сразу в чат, строки читаемого лога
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
