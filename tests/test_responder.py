"""Ответчик: один вызов модели, действия по порядку, проверки кода, поправки."""

from datetime import UTC, datetime

import pytest

from tests.fakes import FakeLLM
from tgbot.agents.responder import ACTIONS, SCHEMA, SYSTEM, build_prompt, run_responder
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

    def __init__(self, fail_send: bool = False, fail_mem: bool = False):
        self.done: list[tuple] = []
        self.notes: list[str] = []
        self.fail_send = fail_send
        self.fail_mem = fail_mem
        self._id = 1000
        self._fid = 10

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

    async def remember_add(self, text):
        if self.fail_mem:
            raise RuntimeError("диск")
        self._fid += 1
        self.done.append(("add", text))
        return Fact(f"f{self._fid}", text, T, T)

    async def remember_update(self, id, text):
        self.done.append(("update", id, text))
        return Fact(id, text, T, T)

    async def remember_delete(self, id):
        self.done.append(("delete", id))
        return True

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
        "Известные факты (с id):",
        "[f1] Вова болеет за Спартак",
        "[f2] Тимур болеет за ЦСКА",
        "",
        "Текущий разговор (формат «[id] время автор → [ответ на id]: текст»):",
        "— 8 окт —",
        "[120] 18:42 Вова: ЦСКА сольёт",
        "[121] 18:42 Тимур: посмотрим",
        "",
        "Необработанные сообщения:",
        "— 8 окт —",
        "[123] 18:42 Вова → [120]: бот, кто выиграет?",
    ]


def test_build_prompt_empty():
    parts = build_prompt("", [], MSGS, set(MSGS[i].id for i in range(3)), now=NOW)
    assert parts[0] == "Память о чате:\n(пусто)"
    assert "Известные факты (с id):\n(нет)\n" in parts[1]
    assert "Текущий разговор (формат «[id] время автор → [ответ на id]: текст»):\n(сообщений нет)" in parts[1]


async def test_one_call_with_cached_memory_part():
    res, _, llm = await run([])
    assert len(llm.calls) == 1 and len(res.calls) == 1 and res.calls[0].step == "responder"
    c = llm.calls[0]
    assert c["model"] == "smart" and c["system"] == SYSTEM and c["schema"] == SCHEMA
    assert "«Бот»" in c["system"]
    assert c["parts"][0] == "Память о чате:\n" + SUMMARY  # неизменная часть идёт первой и кешируется
    assert c["parts"][1].startswith("Сейчас: ")
    assert SCHEMA["properties"]["actions"]["items"]["properties"]["action"]["enum"] == list(ACTIONS)


# ---------- действия ----------


async def test_actions_run_in_order():
    res, tools, _ = await run([
        act("react", "120", "🤔"),
        act("answer", "123", "Ставлю на ничью"),
        act("remember_add", text="Вова спорит с Тимуром на пиво"),
        act("message", text="кстати, кто идёт смотреть?"),
    ])
    assert tools.done == [
        ("react", "120", "🤔"),
        ("answer", "123", "Ставлю на ничью"),
        ("add", "Вова спорит с Тимуром на пиво"),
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
        act("remember_update", "f99", "что-то"),
        act("message", text="  "),
        act("react", "123", ""),
        act("answer", "", "кому?"),
        act("remember_delete", "f404"),
        act("remember_update", "f1", "Вова болеет за Спартак с детства"),
        act("answer", "123", "ничья"),
    ])
    assert tools.done == [("update", "f1", "Вова болеет за Спартак с детства"), ("answer", "123", "ничья")]
    assert res.notes == [
        "answer: сообщение 999 не найдено",
        "remember_update: факт f99 не из известных",
        "message: пустой текст",
        "react: пустой эмодзи",
        "answer: сообщение (пусто) не найдено",
        "remember_delete: факт f404 не из известных",
    ]
    assert tools.notes == res.notes
    assert res.chat_actions == 1


async def test_unknown_action_without_strict():
    llm = FakeLLM({"responder": [{"actions": [act("ban", "120"), {"id": "120"}, "react", act("react", "120", "👍")]}]})
    tools = FakeTools()
    res = await run_responder(llm, "smart", SUMMARY, FACTS, MSGS, {"123"}, tools)
    assert res.notes == ["ban: неизвестное действие ban", ": неизвестное действие (пусто)"]
    assert tools.done == [("react", "120", "👍")]  # не-объект в списке молча пропущен


async def test_fact_added_in_run_can_be_updated_and_deleted():
    res, tools, _ = await run([
        act("remember_add", text="Тимур сменил работу"),
        act("remember_update", "f11", "Тимур сменил работу в октябре"),
        act("remember_delete", "f1"),
        act("remember_update", "f1", "уже удалён"),
    ])
    assert tools.done == [
        ("add", "Тимур сменил работу"),
        ("update", "f11", "Тимур сменил работу в октябре"),
        ("delete", "f1"),
    ]
    assert res.notes == ["remember_update: факт f1 не из известных"]
    assert res.chat_actions == 0


async def test_send_error_is_swallowed_and_rest_runs():
    tools = FakeTools(fail_send=True)
    res, tools, _ = await run([
        act("message", text="привет"),
        act("react", "123", "👍"),
        act("remember_add", text="Вова ждёт матча"),
    ], tools)
    assert tools.done == [("add", "Вова ждёт матча")]
    assert res.chat_actions == 0 and res.notes == []


async def test_memory_error_is_swallowed():
    res, tools, _ = await run([act("remember_add", text="x"), act("answer", "123", "ок")], FakeTools(fail_mem=True))
    assert tools.done == [("answer", "123", "ок")] and res.chat_actions == 1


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
