"""Тесты агентов: форматирование, фильтр, агент-ассоциаций."""

from datetime import UTC, datetime

import pytest

from tests.fakes import FakeLLM
from tgbot import prompts
from tgbot.agents.common import (
    day_month,
    format_messages_by_day,
    format_messages_plain,
    local,
    now_line,
    weekday,
)
from tgbot.agents.filter import SCHEMA as FILTER_SCHEMA
from tgbot.agents.filter import run_filter
from tgbot.agents.associations import run_associations
from tgbot.models import Message, StepFailed


def msg(id, author, text, reply_to=None, is_bot=False, minute=0, day=8, hour=18):
    ts = datetime(2026, 10, day, hour, minute, tzinfo=UTC)
    return Message(id=id, author=author, text=text, ts=ts, reply_to=reply_to, is_bot=is_bot)


MSGS = [
    msg("120", "Тимур", "кто сегодня играет?", minute=40),
    msg("121", "Вова", "Спартак с ЦСКА", reply_to="120", minute=41),
    msg("122", "Колобок", "будет жарко", is_bot=True, minute=42),
    msg("123", "Вова", "бот, кто выиграет?", reply_to="122", minute=42),
]


# ---------- время ----------


def test_time_helpers_utc():
    d = datetime(2026, 10, 9, 15, 25, tzinfo=UTC)  # пятница
    assert day_month(d) == "9 окт"
    assert weekday(d) == "пт"
    assert now_line(d) == "пт, 9 окт 15:25"
    assert day_month(datetime(2026, 5, 1, tzinfo=UTC)) == "1 мая"
    # время без пояса считается UTC
    assert local(datetime(2026, 10, 9, 15, 25)) == d


def test_time_helpers_in_chat_timezone(tz):
    tz("Europe/Chisinau")  # UTC+3 летом-осенью
    d = datetime(2026, 10, 9, 22, 30, tzinfo=UTC)
    assert local(d).hour == 1
    assert now_line(d) == "сб, 10 окт 01:30"  # в Кишинёве уже суббота
    assert format_messages_plain([msg("1", "Вова", "ночь", hour=22, minute=30, day=9)]) == "01:30 Вова: ночь"


def test_timezone_reset_after_fixture():
    # предыдущий тест ставил Кишинёв, фикстура вернула UTC
    assert now_line(datetime(2026, 10, 9, 22, 30, tzinfo=UTC)) == "пт, 9 окт 22:30"


# ---------- format_messages_plain ----------


def test_format_plain():
    assert format_messages_plain(MSGS).splitlines() == [
        "18:40 Тимур: кто сегодня играет?",
        "| Тимур: кто сегодня играет?",  # над ответом — исходное сообщение, как в Discord
        "18:41 Вова: Спартак с ЦСКА",
        "18:42 Бот: будет жарко",  # бот всегда «Бот», а не своё имя
        "| Бот: будет жарко",
        "18:42 Вова: бот, кто выиграет?",
    ]
    assert "[" not in format_messages_plain(MSGS)  # без id
    assert format_messages_plain([]) == "(сообщений нет)"


def test_format_plain_reply_targets():
    lone = msg("200", "Лёша", "ага", reply_to="1")
    assert format_messages_plain([lone]) == "| раннее сообщение\n18:00 Лёша: ага"
    long = msg("201", "Лёша", "помните как в прошлом году мы забыли уголь и жарили шашлык на дровах из забора")
    reply = msg("202", "Вова", "ещё бы", reply_to="201")
    # исходное обрезается по словам до ~60 символов
    quote = "| Лёша: помните как в прошлом году мы забыли уголь и жарили шашлык..."
    assert format_messages_plain([long, reply]).splitlines()[1:] == [quote, "18:00 Вова: ещё бы"]
    # исходное есть только в контексте
    assert format_messages_plain([reply], context=[long]) == quote + "\n18:00 Вова: ещё бы"
    # короткое исходное не обрезается, перенос строки в исходном → пробел, в тексте → ⏎
    two = msg("203", "Тимур", "да\nнет")
    re2 = msg("204", "Вова", "так\nда или нет", reply_to="203")
    assert format_messages_plain([re2], context=[two]) == "| Тимур: да нет\n18:00 Вова: так ⏎ да или нет"


def test_format_forwarded_shows_origin():
    fwd = Message("300", "Вова", "смотрите", datetime(2026, 10, 8, 18, 0, tzinfo=UTC), forwarded_from="Игнат")
    assert format_messages_plain([fwd]) == "18:00 Вова (переслано от Игнат): смотрите"
    assert format_messages_by_day([fwd]).splitlines()[1] == "[300] 18:00 Вова (переслано от Игнат): смотрите"
    reply = msg("301", "Тимур", "ого", reply_to="300")
    assert format_messages_plain([reply], context=[fwd]).splitlines()[0] == "| Вова: смотрите"  # в цитате — кто переслал


def test_format_plain_long_word_cut():
    word = msg("1", "Лёша", "а" * 50)
    reply = msg("2", "Вова", "что", reply_to="1")
    word = msg("1", "Лёша", "а" * 80)
    assert format_messages_plain([reply], context=[word]).startswith("| Лёша: " + "а" * 60 + "...\n")


# ---------- format_messages_by_day ----------


def test_format_by_day():
    msgs = [
        msg("118", "Тимур", "вчерашнее", day=7, hour=23, minute=50),
        msg("120", "Тимур", "кто сегодня играет?", minute=40),
        msg("121", "Вова", "Спартак\nс ЦСКА", reply_to="120", minute=41),
        msg("122", "Колобок", "будет жарко", is_bot=True, minute=42),
        msg("130", "Вова", "утро", day=9, hour=9, minute=5),
    ]
    assert format_messages_by_day(msgs).splitlines() == [
        "— 7 окт —",
        "[118] 23:50 Тимур: вчерашнее",
        "— 8 окт —",
        "[120] 18:40 Тимур: кто сегодня играет?",
        "| [120] Тимур: кто сегодня играет?",
        "[121] 18:41 Вова: Спартак ⏎ с ЦСКА",
        "[122] 18:42 Бот: будет жарко",
        "— 9 окт —",
        "[130] 09:05 Вова: утро",
    ]
    assert format_messages_by_day([]) == "(сообщений нет)"


def test_format_by_day_uses_chat_timezone(tz):
    tz("Europe/Chisinau")
    msgs = [msg("1", "Вова", "поздно", day=8, hour=20, minute=30), msg("2", "Тимур", "ещё позже", day=8, hour=21, minute=5)]
    # 20:30 UTC = 23:30 8 окт, 21:05 UTC = 00:05 9 окт по Кишинёву
    assert format_messages_by_day(msgs).splitlines() == [
        "— 8 окт —", "[1] 23:30 Вова: поздно", "— 9 окт —", "[2] 00:05 Тимур: ещё позже",
    ]


# ---------- фильтр ----------


async def test_filter_pass_and_prompt():
    llm = FakeLLM({"filter": [{"decision": "pass"}]}, strict=True)
    res, call = await run_filter(llm, "cheap", MSGS, {"123"})
    assert res.decision == "pass"
    assert call.step == "filter" and call.model == "cheap"
    c = llm.calls[0]
    assert c["schema"] == FILTER_SCHEMA and list(FILTER_SCHEMA["properties"]) == ["decision"]
    prompt = c["prompt"]
    assert "[" not in prompt  # без id
    assert prompt.startswith("Текущий разговор (строка с «|» над сообщением — то, на что оно отвечает):\n")
    assert "Сводка" not in prompt and "Колобок" not in prompt  # ни сводки, ни имени бота
    current, new = prompt.split("\n\nНеобработанные сообщения:\n")
    assert "18:42 Бот: будет жарко" in current and MSGS[3].text not in current
    # исходное сообщение ищется и среди обработанных
    assert new == "| Бот: будет жарко\n18:42 Вова: бот, кто выиграет?"
    assert "Колобок" not in c["system"]


async def test_filter_skip_and_garbage_decision():
    llm = FakeLLM({"filter": [{"decision": "skip"}, {"decision": "может быть"}]})
    res, _ = await run_filter(llm, "cheap", MSGS, set())
    assert res.decision == "skip"
    res, _ = await run_filter(llm, "cheap", MSGS, set())
    assert res.decision == "skip"  # непонятный ответ (без strict) = молчим
    assert "(сообщений нет)" in llm.calls[0]["prompt"].split("Необработанные сообщения:\n")[1]


async def test_filter_broken_json_twice_fails():
    llm = FakeLLM({"filter": ["{oops", "still bad"]})
    with pytest.raises(StepFailed):
        await run_filter(llm, "cheap", MSGS, set())
    assert len(llm.calls) == 2


# ---------- агент-ассоциаций ----------


async def test_queries_cleanup():
    answer = {"queries": ["  университет, где учится Тимур ", "Вова", "", "Вова", 5, None, "   ", "Колобок"]}
    llm = FakeLLM({"associations": [answer]})
    queries, call = await run_associations(llm, "cheap", MSGS, {"123"}, summary="9 окт 15:00 — Спорили о матче.")
    assert queries == ["университет, где учится Тимур", "Вова", "Колобок"]
    assert call.step == "associations"
    c = llm.calls[0]
    assert c["system"] == prompts.text("associations", "system")
    assert "столько, сколько нужно" in c["system"]  # лимита на число запросов нет
    current, new = c["prompt"].split("\n\nНеобработанные сообщения:\n")
    assert current.startswith("Память о чате:\n9 окт 15:00 — Спорили о матче.\n\nТекущий разговор")
    assert new == "| Бот: будет жарко\n18:42 Вова: бот, кто выиграет?"


async def test_queries_all_kept_and_empty():
    many = [f"запрос {i}" for i in range(20)]
    llm = FakeLLM({"associations": [{"queries": [*many, "запрос 0"]}, {"queries": []}, {}]})
    queries, _ = await run_associations(llm, "cheap", MSGS, set())
    assert queries == many  # сколько агент составил, столько и остаётся; повторы убраны
    assert (await run_associations(llm, "cheap", MSGS, set()))[0] == []
    assert (await run_associations(llm, "cheap", MSGS, set()))[0] == []  # без поля queries


async def test_queries_strict_schema_fails():
    llm = FakeLLM({"associations": [{"queries": "Вова"}, {"queries": [1]}]}, strict=True)
    with pytest.raises(StepFailed):
        await run_associations(llm, "cheap", MSGS, set())
