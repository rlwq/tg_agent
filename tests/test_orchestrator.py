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


async def test_full_cycle_answers_and_remembers(tmp_path):
    llm = FakeLLM({
        "filter": [{"decision": "pass", "memory_flag": True, "reason": "Вова спросил бота про матч"}],
        "memory": [{"new_pinned_id": "1", "summary": [{"title": "Матч", "who_said_what": "Вова и Тимур спорят",
                                                         "from_ts": "18:40", "to_ts": "18:40"}]}],
        "summarizer": [SUMMARY],
        "responder": [{"action": "answer", "reply_to": "3", "text": "Ставлю на ничью", "emoji": None,
                       "remember": [{"op": "add", "id": None, "text": "Вова спорит с Тимуром о матчах"}]}],
    })
    chat = FakeChat()
    orch, store, ltm = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())

    assert llm.steps() == ["filter", "memory", "summarizer", "responder"]
    assert chat.sent == [("answer", "Ставлю на ничью", "3")]
    assert store.last_messages(1)[0].is_bot  # ответ бота попал в журнал
    assert any(f.text == "Вова спорит с Тимуром о матчах" for f in ltm.search("спорит матч"))
    for line in ("триггер: пауза после цепочки", "фильтр       дальше · память: да", "агент-память",
                 "поиск        2 факта", "ответчик     answer → Вова «бот, кто выиграет?»",
                 "запомнить    + «Вова спорит с Тимуром о матчах»", "подробно: details/1.json"):
        assert line in block, line
    details = json.loads((tmp_path / "details" / "1.json").read_text())
    assert "Вова" in json.dumps(details, ensure_ascii=False)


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
        "memory": ["плохо", "плохо"],
        "summarizer": [SUMMARY],
        "responder": [{"action": "react", "reply_to": "3", "text": None, "emoji": "👍", "remember": []}],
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
        "responder": [{"action": "message", "reply_to": None, "text": "привет", "emoji": None, "remember": []}],
    })
    orch, _, _ = make(tmp_path, llm, FakeChat(fail=True))
    block = await orch.run_cycle(trig())
    assert "отправка" in block and "сеть отвалилась" in block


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
