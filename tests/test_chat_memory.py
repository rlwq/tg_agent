"""Тесты агента памяти о чате: обычный JSON-шаг, промпт с «Сейчас», памятью и разговором по дням."""

from datetime import UTC, datetime

import pytest

from tests.fakes import FakeLLM
from tgbot.agents.common import now_line
from tgbot import prompts
from tgbot.agents.chat_memory import SCHEMA, run_chat_memory
from tgbot.models import Message, StepFailed

NOW = datetime(2026, 10, 9, 15, 25, tzinfo=UTC)


def msg(id, author, text, day=8, minute=0, reply_to=None, is_bot=False):
    ts = datetime(2026, 10, day, 18, minute, tzinfo=UTC)
    return Message(id=id, author=author, text=text, ts=ts, reply_to=reply_to, is_bot=is_bot)


MSGS = [
    msg("120", "Тимур", "кто сегодня играет?", minute=40),
    msg("121", "Вова", "Спартак с ЦСКА", reply_to="120", minute=41),
    msg("122", "Колобок", "будет жарко", is_bot=True, minute=42),
    msg("130", "Вова", "ну что, кто выиграл?", day=9, minute=5),
]
SUMMARY = "Тимур сменил работу (7 окт 10:00)."


async def run(answers, summary=SUMMARY, strict=True, **kw):
    llm = FakeLLM({"chat_memory": answers}, strict=strict)
    res, call = await run_chat_memory(llm, "cheap", summary, MSGS, keep=15, max_words=300, now=NOW, **kw)
    return res, call, llm


async def test_result_and_prompt():
    answer = {"new_pinned_id": " 130 ", "summary": "  8 окт 18:40 Тимур и Вова обсуждали матч Спартак — ЦСКА. "}
    res, call, llm = await run([answer])
    assert res.new_pinned_id == "130"
    assert res.summary == "8 окт 18:40 Тимур и Вова обсуждали матч Спартак — ЦСКА."
    assert call.step == "chat_memory" and call.parsed == answer
    c = llm.calls[0]
    assert c["system"] == prompts.render("chat_memory", "system", keep=15, words=300)
    assert "не больше 15 сообщений" in c["system"] and "не больше 300 слов" in c["system"]
    assert c["schema"] == SCHEMA
    assert c["prompt"].splitlines() == [
        "Сейчас: пт, 9 окт 15:25",
        "",
        "Память:",
        "Тимур сменил работу (7 окт 10:00).",
        "",
        "Текущий разговор (формат «[id] время автор: текст»; строка с «|» над сообщением — то, на что оно отвечает):",
        "— 8 окт —",
        "[120] 18:40 Тимур: кто сегодня играет?",
        "| [120] Тимур: кто сегодня играет?",
        "[121] 18:41 Вова: Спартак с ЦСКА",
        "[122] 18:42 Бот: будет жарко",
        "— 9 окт —",
        "[130] 18:05 Вова: ну что, кто выиграл?",
    ]


async def test_empty_memory_shown_as_empty():
    _, _, llm = await run([{"new_pinned_id": "121", "summary": "матч"}], summary="")
    assert "Память:\n(пусто)\n" in llm.calls[0]["prompt"]


async def test_now_in_chat_timezone(tz):
    tz("Europe/Chisinau")
    _, _, llm = await run([{"new_pinned_id": "121", "summary": "матч"}])
    prompt = llm.calls[0]["prompt"]
    assert prompt.startswith("Сейчас: пт, 9 окт 18:25\n")
    assert "[120] 21:40 Тимур" in prompt


async def test_default_now_is_current_time():
    llm = FakeLLM({"chat_memory": [{"new_pinned_id": "121", "summary": "матч"}]})
    before = now_line(datetime.now(UTC))
    await run_chat_memory(llm, "cheap", "", MSGS, keep=15, max_words=300)
    after = now_line(datetime.now(UTC))
    first = llm.calls[0]["prompt"].splitlines()[0]
    assert first in (f"Сейчас: {before}", f"Сейчас: {after}")


async def test_missing_fields_are_empty_strings():
    res, _, _ = await run([{"new_pinned_id": None}], strict=False)
    assert res.new_pinned_id == "" and res.summary == ""


async def test_bad_answer_twice_fails():
    bad = {"new_pinned_id": "121"}  # нет summary
    llm = FakeLLM({"chat_memory": [bad, bad]}, strict=True)
    with pytest.raises(StepFailed, match="summary"):
        await run_chat_memory(llm, "cheap", SUMMARY, MSGS, keep=15, max_words=300, now=NOW)
    assert len(llm.calls) == 2


async def test_retry_after_broken_json():
    res, call, llm = await run(["{не json", {"new_pinned_id": "121", "summary": "матч"}])
    assert res.new_pinned_id == "121" and call.attempts == 2
    assert llm.steps() == ["chat_memory", "chat_memory"]
