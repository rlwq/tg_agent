"""Цикл целиком: фейковые LLM и чат, настоящие хранилище, память и логи."""

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest

from tgbot.config import Settings
from tgbot.memory.long_term import HashEmbedder, LongTermMemory
from tgbot.memory.short_term import ShortTermMemory
from tgbot.models import Message, Trigger, TriggerKind
from tgbot.orchestrator import Orchestrator
from tgbot.storage import Store
from tests.fakes import FakeLLM

T0 = datetime(2026, 10, 8, 18, 40, tzinfo=UTC)


class FakeChat:
    def __init__(self, fail: bool = False):
        self.sent: list[tuple] = []
        self.fail = fail
        self._id = 1000

    async def answer(self, reply_to, text):
        return self._send("answer", text, reply_to)

    async def message(self, text):
        return self._send("message", text, None)

    async def react(self, msg_id, emoji):
        self.sent.append(("react", emoji, msg_id))

    def _send(self, kind, text, reply_to):
        if self.fail:
            raise RuntimeError("сеть отвалилась")
        self._id += 1
        self.sent.append((kind, text, reply_to))
        return Message(str(self._id), "Бот", text, T0, reply_to=reply_to, is_bot=True)


def make(tmp_path, llm, chat=None):
    s = Settings()
    store = Store(":memory:")
    for i, (who, text) in enumerate([
        ("Вова", "сегодня матч Спартак ЦСКА"),
        ("Тимур", "ЦСКА порвёт"),
        ("Вова", "бот, кто выиграет?"),
    ]):
        store.add_message(Message(str(i + 1), who, text, T0 + timedelta(seconds=i)))
    ltm = LongTermMemory(store, HashEmbedder(), s)
    ltm.add("Вова болеет за Спартак")
    ltm.add("Тимур болеет за ЦСКА")
    orch = Orchestrator(s, store, ShortTermMemory(store, s), ltm, llm, chat or FakeChat(), "Бот", tmp_path)
    return orch, store, ltm


def trig(kind=TriggerKind.BURST_PAUSE):
    return Trigger(kind, T0 + timedelta(seconds=20), chain_start_id="1", chain_len=3, pause_s=17)


SUMMARY = {"situation": "Спорят о матче, Вова ждёт мнения бота", "relevant_topics": [],
           "relevant_facts": [{"id": "f1", "text": "Вова болеет за Спартак"}], "key_messages": ["3"]}


SHIFT = [("shift_chat", {"new_pinned_id": "1", "summary": [
    {"title": "Матч", "who_said_what": "Вова и Тимур спорят", "from_ts": "08.10 18:40", "to_ts": "08.10 18:40"}]})]


async def test_full_cycle_chain_of_actions(tmp_path):
    llm = FakeLLM({
        "filter": [{"decision": "pass", "memory_flag": True, "reason": "Вова спросил бота про матч"}],
        "memory": [SHIFT],
        "summarizer": [SUMMARY],
        "responder": [
            [("react", {"message_id": "2", "emoji": "🤔"}),
             ("answer", {"reply_to": "3", "text": "Ставлю на ничью"}),
             ("remember_add", {"text": "Вова спорит с Тимуром о матчах"})],
            [("answer", {"reply_to": "999", "text": "ещё"})],
            [("react", {"message_id": "1001", "emoji": "👍"})],
            "готово",
        ],
    })
    chat = FakeChat()
    orch, store, ltm = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())

    assert llm.steps() == ["filter", "memory", "summarizer", "responder", "responder", "responder", "responder"]
    assert chat.sent == [("react", "🤔", "2"), ("answer", "Ставлю на ничью", "3"), ("react", "👍", "1001")]
    assert store.get_message("1001").is_bot  # ответ бота попал в журнал
    assert any(f.text == "Вова спорит с Тимуром о матчах" for f in ltm.search("спорит матч"))
    body = block.splitlines()[1:-1]
    assert body[3].startswith("поиск        2 факта: ")  # порядок найденного не важен
    body[3] = "поиск"
    assert body == [
        "фильтр       дальше · память: да",
        "             «Вова спросил бота про матч»",
        "агент-память закреплённое не сдвинуто · новая тема «Матч»",
        "поиск",
        "саммарайзер  «Спорят о матче, Вова ждёт мнения бота»",
        "ответчик     react 🤔 → Тимур «ЦСКА порвёт»",
        "             answer → Вова «бот, кто выиграет?»",
        "             «Ставлю на ничью»",
        "запомнить    + «Вова спорит с Тимуром о матчах»",
        "ответчик     поправка: answer: сообщение 999 не найдено",
        "             react 👍 → Бот «Ставлю на ничью»",
    ]
    assert "подробно: details/1.json" in block
    details = json.loads((tmp_path / "details" / "1.json").read_text())
    assert [s["step"] for s in details["steps"]].count("responder") == 4


async def test_memory_do_nothing_and_silent_responder(tmp_path):
    llm = FakeLLM({
        "filter": [{"decision": "pass", "memory_flag": True, "reason": "вопрос боту"}],
        "memory": [[("do_nothing", {})]],
        "summarizer": [SUMMARY],
        "responder": ["сказать нечего"],
    })
    chat = FakeChat()
    orch, store, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert "агент-память ничего не делаем" in block
    assert "ответчик     молчим" in block and "запомнить" not in block
    assert chat.sent == [] and store.get_state("pinned_id") is None


async def test_skip_is_two_lines(tmp_path):
    llm = FakeLLM({"filter": [{"decision": "skip", "memory_flag": False, "reason": "болтают между собой"}]})
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    assert len(block.strip().splitlines()) == 2
    assert "молчим" in block


async def test_filter_broken_json_twice_means_silence(tmp_path):
    llm = FakeLLM({"filter": ["{не json", "опять не json"]})
    chat = FakeChat()
    orch, _, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert "ОШИБКА" in block and chat.sent == []


async def test_memory_agent_failure_keeps_going(tmp_path):
    llm = FakeLLM({
        "filter": [{"decision": "pass", "memory_flag": True, "reason": "вопрос боту"}],
        "memory": [RuntimeError("500")],
        "summarizer": [SUMMARY],
        "responder": [[("react", {"message_id": "3", "emoji": "👍"})]],
    })
    chat = FakeChat()
    orch, store, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert "агент-память ОШИБКА" in block
    assert store.get_state("pinned_id") is None
    assert chat.sent == [("react", "👍", "3")]


async def test_send_error_is_logged(tmp_path):
    llm = FakeLLM({
        "filter": [{"decision": "pass", "memory_flag": False, "reason": "вопрос боту"}],
        "summarizer": [SUMMARY],
        "responder": [[("message", {"text": "привет"})], "не вышло"],
    })
    orch, _, _ = make(tmp_path, llm, FakeChat(fail=True))
    block = await orch.run_cycle(trig())
    assert "ответчик     молчим" in block
    assert "отправка     ОШИБКА · message: RuntimeError: сеть отвалилась" in block
    tool_result = llm.calls[-1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] and "не отправилось: сеть отвалилась" in tool_result["content"]


async def test_responder_api_error_mid_chain(tmp_path):
    llm = FakeLLM({
        "filter": [{"decision": "pass", "memory_flag": False, "reason": "вопрос боту"}],
        "summarizer": [SUMMARY],
        "responder": [[("answer", {"reply_to": "3", "text": "ничья"})], RuntimeError("500")],
    })
    chat = FakeChat()
    orch, _, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert chat.sent == [("answer", "ничья", "3")]
    assert "ответчик     answer → Вова «бот, кто выиграет?»" in block
    assert "ответчик     ОШИБКА" in block and "молчим" not in block


async def test_triggers_during_cycle_merge_into_one_rerun(tmp_path):
    gate = asyncio.Event()

    class SlowLLM(FakeLLM):
        async def _complete(self, *a, **kw):
            if a[0] == "filter" and len(self.calls) == 0:
                await gate.wait()
            return await super()._complete(*a, **kw)

    skip = {"decision": "skip", "memory_flag": False, "reason": "нечего"}
    llm = SlowLLM({"filter": [skip, skip, skip]})
    orch, store, _ = make(tmp_path, llm)
    orch.fire(trig())
    await asyncio.sleep(0)
    orch.fire(trig(TriggerKind.BURST_N))
    orch.fire(trig(TriggerKind.PING))
    gate.set()
    await orch.wait_idle()
    assert llm.steps() == ["filter", "filter"]  # три триггера → цикл и один перезапуск
    assert store.get_state("cycle_n") == 2
