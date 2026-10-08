"""Тесты агентов: промпты собираются, правила кода применяются."""

from datetime import UTC, datetime

import pytest

from tests.fakes import FakeLLM
from tgbot.agents.common import format_messages, format_topics
from tgbot.agents.filter import run_filter
from tgbot.agents.memory_agent import run_memory_agent
from tgbot.agents.responder import run_responder
from tgbot.agents.summarizer import run_summarizer
from tgbot.models import Fact, Message, StepFailed, SummaryResult, Topic, Trigger, TriggerKind


def msg(id, author, text, reply_to=None, is_bot=False, minute=0):
    return Message(id=id, author=author, text=text, ts=datetime(2026, 10, 8, 18, minute, tzinfo=UTC), reply_to=reply_to, is_bot=is_bot)


NOW = datetime(2026, 10, 8, 18, 50, tzinfo=UTC)
MSGS = [
    msg("120", "Тимур", "кто сегодня играет?", minute=40),
    msg("121", "Вова", "Спартак с ЦСКА", reply_to="120", minute=41),
    msg("122", "Бот", "будет жарко", is_bot=True, minute=42),
    msg("123", "Вова", "бот, кто выиграет?", minute=42),
]
FACTS = [
    Fact("f1", "Вова болеет за Спартак", NOW, NOW),
    Fact("f2", "Тимур болеет за ЦСКА", NOW, NOW),
]
TOPICS = [Topic("Работа", "Тимур сменил работу", "07.10 10:00", "07.10 11:00")]


def test_format_messages():
    text = format_messages(MSGS)
    lines = text.splitlines()
    assert lines[0] == "[120] 18:40 Тимур: кто сегодня играет?"
    assert lines[1] == "[121] 18:41 Вова → [120]: Спартак с ЦСКА"
    assert lines[2] == "[122] 18:42 Бот (бот): будет жарко"
    marked = format_messages(MSGS, new_ids={"123"}).splitlines()
    assert marked[3].startswith("* [123]") and marked[0].startswith("  [120]")
    assert "07.10" in format_topics(TOPICS)
    assert format_messages([]) == "(сообщений нет)"


# ---------- фильтр ----------


async def test_filter_pass():
    llm = FakeLLM({"filter": [{"decision": "pass", "memory_flag": True, "reason": "Вова спросил бота"}]}, strict=True)
    trig = Trigger(TriggerKind.PING, NOW, chain_start_id="123")
    res, call = await run_filter(llm, "cheap", trig, TOPICS, MSGS, {"123"}, "Бот", ["Вова", "Тимур"])
    assert res.decision == "pass" and res.memory_flag is True and res.reason == "Вова спросил бота"
    prompt = llm.calls[0]["prompt"]
    assert "ping" in prompt and "* [123]" in prompt and "Работа" in prompt and "Вова, Тимур" in prompt
    assert call.step == "filter"


async def test_filter_broken_json_twice_fails():
    llm = FakeLLM({"filter": ["{oops", "still bad"]})
    with pytest.raises(StepFailed):
        await run_filter(llm, "cheap", Trigger(TriggerKind.BURST_N, NOW), [], MSGS, set(), "Бот", [])


# ---------- агент-память ----------


async def test_memory_agent_parses():
    answer = {
        "new_pinned_id": "121",
        "summary": [
            {"title": "Работа", "who_said_what": "Тимур сменил работу", "from_ts": "07.10 10:00", "to_ts": "07.10 11:00"},
            {"title": "Матч", "who_said_what": "Тимур спросил, кто играет", "from_ts": "08.10 18:40", "to_ts": "08.10 18:40"},
            {"title": "  ", "who_said_what": "пустая тема", "from_ts": "", "to_ts": ""},
        ],
    }
    llm = FakeLLM({"memory": [answer]}, strict=True)
    res, _ = await run_memory_agent(llm, "cheap", TOPICS, MSGS, "Бот")
    assert res.new_pinned_id == "121"
    assert [t.title for t in res.summary] == ["Работа", "Матч"]
    assert "08.10 18:40" in llm.calls[0]["prompt"]  # память видит даты


# ---------- саммарайзер ----------


async def test_summarizer_filters_facts_and_keys():
    answer = {
        "situation": "Спорят о матче",
        "relevant_topics": ["Матч", ""],
        "relevant_facts": [
            {"id": "f1", "text": "Вова фанат Спартака (переврано)"},
            {"id": "f99", "text": "выдуманный факт"},
            {"id": "f1", "text": "повтор"},
        ],
        "key_messages": ["123", "999", "123", "121"],
    }
    llm = FakeLLM({"summarizer": [answer]}, strict=True)
    res, _ = await run_summarizer(llm, "cheap", TOPICS, MSGS, FACTS, "Вова спросил бота", "Бот")
    assert [f.id for f in res.relevant_facts] == ["f1"]
    assert res.relevant_facts[0].text == "Вова болеет за Спартак"  # дословно из найденных
    assert res.key_messages == ["123", "121"]
    assert res.relevant_topics == ["Матч"]
    assert "[f2] Тимур болеет за ЦСКА" in llm.calls[0]["prompt"]
    assert "Вова спросил бота" in llm.calls[0]["prompt"]


# ---------- ответчик ----------

SUMMARY = SummaryResult("Спорят о матче", ["Матч"], FACTS[:1], ["121"])


def resp(**kw):
    base = {"action": "silent", "reply_to": None, "text": None, "emoji": None, "remember": []}
    base.update(kw)
    return base


async def run_resp(answer):
    llm = FakeLLM({"responder": [answer]}, strict=True)
    return await run_responder(llm, "smart", SUMMARY, [MSGS[1]], MSGS[-2:], "Бот")


async def test_responder_answer_ok():
    res, call, notes = await run_resp(resp(action="answer", reply_to="123", text="Ставлю на ничью"))
    assert (res.action, res.reply_to, res.text) == ("answer", "123", "Ставлю на ничью")
    assert notes == []
    assert call.step == "responder"


async def test_responder_answer_key_message_ok():
    res, _, notes = await run_resp(resp(action="answer", reply_to="121", text="ага"))
    assert res.action == "answer" and res.reply_to == "121" and notes == []


async def test_responder_bad_reply_to_becomes_message():
    res, _, notes = await run_resp(resp(action="answer", reply_to="999", text="Ставлю на ничью"))
    assert res.action == "message" and res.reply_to is None and res.text == "Ставлю на ничью"
    assert any("999" in n and "message" in n for n in notes)


async def test_responder_react_without_reply_to_silent():
    res, _, notes = await run_resp(resp(action="react", emoji="🔥"))
    assert res.action == "silent" and res.emoji is None
    assert notes
    res, _, _ = await run_resp(resp(action="react", reply_to="123", emoji="🔥"))
    assert (res.action, res.reply_to, res.emoji) == ("react", "123", "🔥")


async def test_responder_empty_text_silent():
    res, _, notes = await run_resp(resp(action="message", text="  "))
    assert res.action == "silent" and notes


async def test_responder_remember_rules():
    remember = [
        {"op": "add", "id": None, "text": "Вова спорит с Тимуром на пиво"},
        {"op": "add", "id": None, "text": ""},
        {"op": "update", "id": "f1", "text": "Вова болеет за Спартак с детства"},
        {"op": "update", "id": "f2", "text": "чужой id"},  # f2 не в relevant_facts
        {"op": "delete", "id": "f77", "text": None},
        {"op": "delete", "id": "f1", "text": None},
    ]
    res, _, notes = await run_resp(resp(remember=remember))
    assert res.action == "silent"
    ops = [(r.op, r.id, r.text) for r in res.remember]
    assert ops == [
        ("add", None, "Вова спорит с Тимуром на пиво"),
        ("update", "f1", "Вова болеет за Спартак с детства"),
        ("delete", "f1", None),
    ]
    assert len(notes) == 3
    assert any("f2" in n for n in notes) and any("f77" in n for n in notes)


async def test_responder_prompt_contains_inputs():
    llm = FakeLLM({"responder": [resp()]})
    await run_responder(llm, "smart", SUMMARY, [MSGS[1]], MSGS[-2:], "Бот")
    p = llm.calls[0]["prompt"]
    assert "[f1] Вова болеет за Спартак" in p
    assert "[121]" in p and "[123]" in p and "Спорят о матче" in p
    assert "Бот" in llm.calls[0]["system"]
