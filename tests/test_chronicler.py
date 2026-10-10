"""Летописец: промпт, проверка изменений кодом, номера фактов вместо id."""

from datetime import UTC, datetime

import pytest

from tests.fakes import FakeLLM
from tgbot.agents.chronicler import SCHEMA, SYSTEM, build_prompt, run_chronicler
from tgbot.models import Fact, Message, StepFailed

T = datetime(2026, 10, 9, 16, 10, tzinfo=UTC)
NOW = datetime(2026, 10, 9, 16, 20, tzinfo=UTC)


def msg(id, author, text, reply_to=None, is_bot=False):
    return Message(id=id, author=author, text=text, ts=T, reply_to=reply_to, is_bot=is_bot)


MSGS = [
    msg("1", "Серёга", "кто завтра на пары?"),
    msg("2", "Серёга", "жопа опять не пришёл"),
    msg("3", "Бот", "а жопа это кто?", is_bot=True),
    msg("4", "Серёга", "Дима Смыковский)", reply_to="3"),
    msg("5", "Алексей", "кстати я с понедельника перевожусь в ТУМ"),
]
NEW = {"2", "4", "5"}
FACTS = [Fact("f4", "Дима Смыковский учится в UTM", T, T), Fact("f9", "Алексей учится в UTM", T, T)]


def ch(action, fact=0, text=""):
    return {"action": action, "fact": fact, "text": text}


async def run(changes, facts=FACTS):
    llm = FakeLLM({"chronicler": [{"changes": changes}]}, strict=True)
    return await run_chronicler(llm, "haiku", facts, MSGS, NEW), llm


def test_build_prompt():
    assert build_prompt(FACTS, MSGS, NEW, now=NOW).splitlines() == [
        "Сейчас: пт, 9 окт 16:20",
        "",
        "Найденные факты:",
        "1. Дима Смыковский учится в UTM",
        "2. Алексей учится в UTM",
        "",
        "Текущий разговор (формат «что ответил → кому ответил»):",
        "16:10 Серёга: кто завтра на пары?",
        "16:10 Бот: а жопа это кто?",
        "",
        "Необработанные сообщения:",
        "16:10 Серёга: жопа опять не пришёл",
        "16:10 Серёга: Дима Смыковский) → Бот: а жопа это кто?",
        "16:10 Алексей: кстати я с понедельника перевожусь в ТУМ",
    ]
    assert "Найденные факты:\n(нет)\n" in build_prompt([], MSGS, NEW, now=NOW)


async def test_changes_map_numbers_to_facts():
    res, llm = await run([
        ch("add", 0, "У Димы Смыковского кличка Жопа"),
        ch("update", 2, "Алексей учится в ТУМ с 12 окт"),
        ch("delete", 1),
    ])
    assert [(c.action, c.text, c.fact and c.fact.id) for c in res.changes] == [
        ("add", "У Димы Смыковского кличка Жопа", None),
        ("update", "Алексей учится в ТУМ с 12 окт", "f9"),
        ("delete", "", "f4"),
    ]
    assert res.skipped == [] and res.call.step == "chronicler"
    c = llm.calls[0]
    assert c["model"] == "haiku" and c["system"] == SYSTEM and c["schema"] == SCHEMA
    assert "«Бот»" in SYSTEM and "Без источника" in SYSTEM and "нормализована" in SYSTEM


def test_prompt_without_new_messages_is_normalization():
    # нормализация старых фактов: сообщений нет, летописец только приводит факты к правилам
    prompt = build_prompt(FACTS, [], set(), now=NOW)
    assert prompt.endswith("Текущий разговор (формат «что ответил → кому ответил»):\n(сообщений нет)\n\n"
                           "Необработанные сообщения:\n(сообщений нет)")
    assert "Если необработанных сообщений нет, только приведи найденные факты к этим правилам" in SYSTEM


async def test_empty_list_is_nothing_new():
    res, _ = await run([])
    assert res.changes == []


async def test_invalid_changes_are_skipped_in_order():
    res, _ = await run([
        ch("update", 3, "нет такого"),
        ch("delete", 0),
        ch("add", 0, "  "),
        ch("update", 1, ""),
        ch("add", 0, "Алексей переводится в ТУМ"),
    ])
    assert [c.action for c in res.changes] == ["skipped", "skipped", "skipped", "skipped", "add"]
    assert res.skipped == [
        "update: факта 3 нет в списке",
        "delete: факта 0 нет в списке",
        "add: пустой текст",
        "update: пустой текст",
    ]


async def test_unknown_action_without_strict():
    llm = FakeLLM({"chronicler": [{"changes": [ch("forget", 1), "мусор", {"fact": "1"}, ch("add", 0, "x")]}]})
    res = await run_chronicler(llm, "haiku", FACTS, MSGS, NEW)
    assert res.skipped == ["неизвестное действие forget", "неизвестное действие (пусто)"]
    assert [c.text for c in res.changes if c.action == "add"] == ["x"]


async def test_api_error_raises_step_failed():
    llm = FakeLLM({"chronicler": [RuntimeError("500")]})
    with pytest.raises(StepFailed) as e:
        await run_chronicler(llm, "haiku", FACTS, MSGS, NEW)
    assert e.value.step == "chronicler"
