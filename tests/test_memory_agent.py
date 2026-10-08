"""Тесты агента-памяти на туллах: do_nothing, shift_chat, нет вызова, несколько вызовов."""

from datetime import UTC, datetime

import pytest

from tests.fakes import FakeLLM
from tgbot.agents.memory_agent import SYSTEM, run_memory_agent
from tgbot.models import Message, StepFailed, Topic


def msg(id, author, text, minute=0):
    return Message(id=id, author=author, text=text, ts=datetime(2026, 10, 8, 18, minute, tzinfo=UTC))


MSGS = [
    msg("120", "Тимур", "кто сегодня играет?", minute=40),
    msg("121", "Вова", "Спартак с ЦСКА", minute=41),
    msg("123", "Вова", "бот, кто выиграет?", minute=42),
]
TOPICS = [Topic("Работа", "Тимур сменил работу", "07.10 10:00", "07.10 11:00")]
SHIFT = {
    "new_pinned_id": "121",
    "summary": [
        {"title": "Работа", "who_said_what": "Тимур сменил работу", "from_ts": "07.10 10:00", "to_ts": "07.10 11:00"},
        {"title": "Матч", "who_said_what": "Тимур спросил, кто играет", "from_ts": "08.10 18:40", "to_ts": "08.10 18:40"},
        {"title": "  ", "who_said_what": "пустая тема", "from_ts": "", "to_ts": ""},
    ],
}


async def test_do_nothing_is_none():
    llm = FakeLLM({"memory": [[("do_nothing", {})]]}, strict=True)
    res, call, notes = await run_memory_agent(llm, "cheap", TOPICS, MSGS, "Бот")
    assert res is None and notes == []
    assert call.step == "memory"
    c = llm.calls[0]
    assert c["system"] == SYSTEM.format(bot="Бот")
    assert [t["name"] for t in c["tools"]] == ["do_nothing", "shift_chat"]
    assert all(t["strict"] is True for t in c["tools"])
    prompt = c["messages"][0]["content"]
    assert "08.10 18:40" in prompt and "Работа" in prompt  # память видит даты и сводку


async def test_shift_chat_result():
    llm = FakeLLM({"memory": [[("shift_chat", SHIFT)]]}, strict=True)
    res, call, notes = await run_memory_agent(llm, "cheap", TOPICS, MSGS, "Бот")
    assert res.new_pinned_id == "121"
    assert [t.title for t in res.summary] == ["Работа", "Матч"]  # тема без названия отброшена
    assert res.summary[1].from_ts == "08.10 18:40"
    assert notes == []
    assert call.parsed["tool_uses"][0]["name"] == "shift_chat"


async def test_no_tool_call_is_none():
    llm = FakeLLM({"memory": ["думаю, ничего не надо"]})
    res, _, notes = await run_memory_agent(llm, "cheap", TOPICS, MSGS, "Бот")
    assert res is None and notes


async def test_two_calls_take_first_with_note():
    llm = FakeLLM({"memory": [[("shift_chat", SHIFT), ("do_nothing", {})]]}, strict=True)
    res, _, notes = await run_memory_agent(llm, "cheap", TOPICS, MSGS, "Бот")
    assert res is not None and res.new_pinned_id == "121"
    assert notes == ["вызвано 2 туллов, взят первый"]
    llm = FakeLLM({"memory": [[("do_nothing", {}), ("shift_chat", SHIFT)]]}, strict=True)
    res, _, notes = await run_memory_agent(llm, "cheap", TOPICS, MSGS, "Бот")
    assert res is None and len(notes) == 1


async def test_bad_input_twice_fails():
    bad = [("shift_chat", {"new_pinned_id": "121"})]  # нет summary
    llm = FakeLLM({"memory": [bad, bad]}, strict=True)
    with pytest.raises(StepFailed, match="summary"):
        await run_memory_agent(llm, "cheap", TOPICS, MSGS, "Бот")
    assert len(llm.calls) == 2
