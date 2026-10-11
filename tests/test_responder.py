"""Ответчик: один вызов модели, действия по порядку, проверки кода, поправки."""

from datetime import UTC, datetime

import pytest

from tests.fakes import FakeLLM
from tgbot import prompts
from tgbot.agents.responder import REACTIONS, SCHEMA, build_prompt, run_responder

SYSTEM = prompts.render("responder", "system", reactions=" ".join(REACTIONS))
from tgbot.models import Fact, Message, StepFailed

T = datetime(2026, 10, 8, 18, 42, tzinfo=UTC)
NOW = datetime(2026, 10, 9, 15, 25, tzinfo=UTC)


def msg(id, author, text, reply_to=None, is_bot=False):
    return Message(id=id, author=author, text=text, ts=T, reply_to=reply_to, is_bot=is_bot)


def act(action, id="", text=""):
    return {"action": action, "id": id, "text": text}


MSGS = [
    msg("120", "Вова", "ЦСКА сольёт"),
    msg("121", "Тимур", "посмотрим"),
    msg("123", "Вова", "бот, кто выиграет?", reply_to="120"),
]
FACTS = [Fact("f1", "Вова болеет за Спартак", T, T), Fact("f2", "Тимур болеет за ЦСКА", T, T)]
SUMMARY = "8 окт 18:40 Вова и Тимур спорят о матче."


class FakeTools:
    """Записывает выполненные действия по порядку."""

    def __init__(self, fail_send: bool = False):
        self.done: list[tuple] = []
        self.notes: list[str] = []
        self.fail_send = fail_send
        self._id = 1000

    async def answer(self, reply_to, text):
        return self._send("answer", reply_to, text)

    async def message(self, text):
        return self._send("message", None, text)

    def _send(self, kind, reply_to, text):
        if self.fail_send:
            raise RuntimeError("сеть отвалилась")
        self._id += 1
        self.done.append((kind, reply_to, text))
        return msg(str(self._id), "Бот", text, reply_to=reply_to, is_bot=True)

    async def react(self, message_id, emoji):
        if self.fail_send:
            raise RuntimeError("сеть отвалилась")
        self.done.append(("react", message_id, emoji))

    def note(self, text):
        self.notes.append(text)


async def run(actions, tools=None, new_ids=frozenset({"123"}), facts=FACTS):
    llm = FakeLLM({"responder": [{"actions": actions}]}, strict=True)
    tools = tools or FakeTools()
    res = await run_responder(llm, "smart", SUMMARY, facts, MSGS, set(new_ids), tools)
    return res, tools, llm


# ---------- промпт ----------


def test_build_prompt_two_parts():
    parts = build_prompt(SUMMARY, FACTS, MSGS, {"123"}, now=NOW)
    assert len(parts) == 2
    assert parts[0] == "Память о чате:\n" + SUMMARY
    assert parts[1].splitlines() == [
        "Сейчас: пт, 9 окт 15:25",
        "",
        "Известные факты:",
        "- Вова болеет за Спартак",
        "- Тимур болеет за ЦСКА",
        "",
        "Текущий разговор (формат «[id] время автор: текст»; строка с «|» над сообщением — то, на что оно отвечает):",
        "— 8 окт —",
        "[120] 18:42 Вова: ЦСКА сольёт",
        "[121] 18:42 Тимур: посмотрим",
        "",
        "Необработанные сообщения:",
        "— 8 окт —",
        "| [120] Вова: ЦСКА сольёт",  # исходное нашлось среди обработанных
        "[123] 18:42 Вова: бот, кто выиграет?",
    ]


def test_build_prompt_empty():
    parts = build_prompt("", [], MSGS, set(MSGS[i].id for i in range(3)), now=NOW)
    assert parts[0] == "Память о чате:\n(пусто)"
    assert "Известные факты:\n(нет)\n" in parts[1]
    assert "Текущий разговор (формат «[id] время автор: текст»; строка с «|» над сообщением — то, на что оно отвечает):\n(сообщений нет)" in parts[1]


async def test_one_call_with_cached_memory_part():
    res, _, llm = await run([])
    assert len(llm.calls) == 1 and len(res.calls) == 1 and res.calls[0].step == "responder"
    c = llm.calls[0]
    assert c["model"] == "smart" and c["system"] == SYSTEM and c["schema"] == SCHEMA
    assert "«Бот»" in c["system"] and "знаешь, что ты бот" in c["system"]
    assert "одна мысль — одно сообщение" in c["system"]
    assert c["parts"][0] == "Память о чате:\n" + SUMMARY  # неизменная часть идёт первой и кешируется
    assert c["parts"][1].startswith("Сейчас: ")
    assert SCHEMA["properties"]["actions"]["items"]["properties"]["action"]["enum"] == ["answer", "message", "react"]
    assert "remember" not in c["system"] and "f1" not in c["parts"][1]  # факты пишет летописец, id фактов не нужны


# ---------- действия ----------


async def test_actions_run_in_order():
    res, tools, _ = await run([
        act("react", "120", "🤔"),
        act("answer", "123", "Ставлю на ничью"),
        act("message", text="кстати, кто идёт смотреть?"),
    ])
    assert tools.done == [
        ("react", "120", "🤔"),
        ("answer", "123", "Ставлю на ничью"),
        ("message", None, "кстати, кто идёт смотреть?"),
    ]
    assert res.chat_actions == 3 and res.notes == [] and tools.notes == []


async def test_empty_list_is_silence():
    res, tools, _ = await run([])
    assert tools.done == [] and res.chat_actions == 0 and res.notes == []


async def test_reply_to_own_message_from_this_run():
    res, tools, _ = await run([
        act("message", text="кстати"),
        act("answer", "1001", "и ещё"),
        act("react", "1002", "🔥"),
    ])
    assert tools.done[1:] == [("answer", "1001", "и ещё"), ("react", "1002", "🔥")]
    assert res.notes == [] and res.chat_actions == 3


async def test_invalid_actions_are_skipped_with_notes():
    res, tools, _ = await run([
        act("answer", "999", "ничья"),
        act("message", text="  "),
        act("react", "123", ""),
        act("answer", "", "кому?"),
        act("answer", "123", "ничья"),
    ])
    assert tools.done == [("answer", "123", "ничья")]
    assert res.notes == [
        "answer: сообщение 999 не найдено",
        "message: пустой текст",
        "react: пустой эмодзи",
        "answer: сообщение (пусто) не найдено",
    ]
    assert tools.notes == res.notes
    assert res.chat_actions == 1


async def test_unknown_action_without_strict():
    llm = FakeLLM({"responder": [{"actions": [
        act("ban", "120"), {"id": "120"}, "react", act("remember_add", text="старое действие"), act("react", "120", "👍"),
    ]}]})
    tools = FakeTools()
    res = await run_responder(llm, "smart", SUMMARY, FACTS, MSGS, {"123"}, tools)
    assert res.notes == ["ban: неизвестное действие ban", ": неизвестное действие (пусто)",
                         "remember_add: неизвестное действие remember_add"]
    assert tools.done == [("react", "120", "👍")]  # не-объект в списке молча пропущен


async def test_send_error_is_swallowed_and_rest_runs():
    tools = FakeTools(fail_send=True)
    res, tools, _ = await run([act("message", text="привет"), act("react", "123", "👍")], tools)
    assert tools.done == [] and res.chat_actions == 0 and res.notes == []


async def test_api_error_raises_step_failed():
    tools = FakeTools()
    llm = FakeLLM({"responder": [RuntimeError("500")]})
    with pytest.raises(StepFailed) as e:
        await run_responder(llm, "smart", SUMMARY, FACTS, MSGS, {"123"}, tools)
    assert e.value.step == "responder" and len(e.value.calls) == 1
    assert tools.done == []


async def test_bad_schema_twice_raises():
    llm = FakeLLM({"responder": [{"actions": [{"action": "answer"}]}, {"actions": "нет"}]}, strict=True)
    with pytest.raises(StepFailed):
        await run_responder(llm, "smart", SUMMARY, FACTS, MSGS, {"123"}, FakeTools())
    assert len(llm.calls) == 2


async def test_reactions_only_from_telegram_list():
    res, tools, _ = await run([act("react", "120", "👑"), act("react", "121", "❤️"), act("react", "123", "🔥")])
    assert tools.done == [("react", "121", "❤"), ("react", "123", "🔥")]  # ❤️ → ❤: без вариативного селектора
    assert res.notes == ["react: реакции 👑 нет в Telegram"]
    assert "👑" not in SYSTEM and "🔥" in SYSTEM and "{reactions}" not in SYSTEM
