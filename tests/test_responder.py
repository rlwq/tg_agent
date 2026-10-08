"""Ответчик: цепочка туллов, проверки кода, результаты для модели."""

from datetime import UTC, datetime

import pytest

from tests.fakes import FakeLLM
from tgbot.agents.responder import run_responder
from tgbot.models import Fact, Message, StepFailed, SummaryResult

T = datetime(2026, 10, 8, 18, 42, tzinfo=UTC)


def msg(id, author, text, reply_to=None, is_bot=False):
    return Message(id=id, author=author, text=text, ts=T, reply_to=reply_to, is_bot=is_bot)


MSGS = [
    msg("120", "Вова", "ЦСКА сольёт"),
    msg("121", "Тимур", "посмотрим"),
    msg("123", "Вова", "бот, кто выиграет?", reply_to="120"),
]
FACTS = [Fact("f1", "Вова болеет за Спартак", T, T)]
SUMMARY = SummaryResult("Спорят о матче", ["Матч"], FACTS, ["120"])


class FakeTools:
    """Записывает выполненные действия по порядку."""

    def __init__(self, fail_send: bool = False):
        self.done: list[tuple] = []
        self.notes: list[str] = []
        self.fail_send = fail_send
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
        self.done.append(("react", message_id, emoji))

    async def remember_add(self, text):
        self._fid += 1
        self.done.append(("add", text))
        return Fact(f"f{self._fid}", text, T, T), None

    async def remember_update(self, id, text):
        self.done.append(("update", id, text))
        return Fact(id, text, T, T)

    async def remember_delete(self, id):
        self.done.append(("delete", id))
        return True

    def note(self, text):
        self.notes.append(text)


async def run(turns, tools=None):
    llm = FakeLLM({"responder": turns}, strict=True)
    tools = tools or FakeTools()
    res = await run_responder(llm, "smart", SUMMARY, [MSGS[0]], MSGS[1:], "Бот", tools)
    return res, tools, llm


def results(llm, call_no):
    """tool_result-ы, которые модель получила к вызову call_no: {tool_use_id: (content, is_error)}."""
    last = llm.calls[call_no]["messages"][-1]
    assert last["role"] == "user"
    return {r["tool_use_id"]: (r["content"], r["is_error"]) for r in last["content"]}


async def test_chain_runs_in_order_and_results_go_back():
    res, tools, llm = await run([
        [("react", {"message_id": "120", "emoji": "🤔"}),
         ("answer", {"reply_to": "123", "text": "Ставлю на ничью"}),
         ("remember_add", {"text": "Вова спорит с Тимуром на пиво"})],
        "готово",
    ])
    assert tools.done == [("react", "120", "🤔"), ("answer", "123", "Ставлю на ничью"),
                          ("add", "Вова спорит с Тимуром на пиво")]
    assert results(llm, 1) == {
        "tu_1": ("реакция поставлена", False),
        "tu_2": ("отправлено, id 1001", False),
        "tu_3": ("добавлен f11", False),
    }
    # ход ассистента дописан в messages перед результатами
    assert llm.calls[1]["messages"][-2]["role"] == "assistant"
    assert res.chat_actions == 2 and res.notes == [] and res.final_text == "готово"
    assert len(res.calls) == 2 and all(c.step == "responder" for c in res.calls)


async def test_reply_to_own_message_from_this_chain():
    res, tools, llm = await run([
        [("message", {"text": "кстати"})],
        [("answer", {"reply_to": "1001", "text": "и ещё"}), ("react", {"message_id": "1001", "emoji": "🔥"})],
    ])
    assert tools.done[1] == ("answer", "1001", "и ещё")
    assert tools.done[2] == ("react", "1001", "🔥")
    assert res.notes == [] and res.chat_actions == 3


async def test_bad_ids_are_errors_and_model_fixes_them():
    res, tools, llm = await run([
        [("answer", {"reply_to": "999", "text": "ничья"}),
         ("remember_update", {"id": "f99", "text": "что-то"}),
         ("message", {"text": "  "}),
         ("react", {"message_id": "123", "emoji": ""})],
        [("answer", {"reply_to": "123", "text": "ничья"}),
         ("remember_update", {"id": "f1", "text": "Вова болеет за Спартак с детства"})],
    ])
    assert results(llm, 1) == {
        "tu_1": ("сообщение 999 не найдено", True),
        "tu_2": ("факт f99 не из известных", True),
        "tu_3": ("пустой текст", True),
        "tu_4": ("пустой эмодзи", True),
    }
    assert tools.done == [("answer", "123", "ничья"), ("update", "f1", "Вова болеет за Спартак с детства")]
    assert len(res.notes) == 4 and tools.notes == res.notes
    assert "999" in res.notes[0] and "f99" in res.notes[1]


async def test_fact_added_in_chain_can_be_updated_and_deleted():
    res, tools, llm = await run([
        [("remember_add", {"text": "Тимур сменил работу"})],
        [("remember_update", {"id": "f11", "text": "Тимур сменил работу в октябре"}),
         ("remember_delete", {"id": "f1"})],
    ])
    assert results(llm, 2) == {"tu_2": ("f11 обновлён", False), "tu_3": ("f1 удалён", False)}
    assert res.notes == [] and res.chat_actions == 0


async def test_duplicate_fact_hint():
    class DupTools(FakeTools):
        async def remember_add(self, text):
            return Fact("f15", text, T, T), FACTS[0]

    _, _, llm = await run([[("remember_add", {"text": "Вова фанат Спартака"})]], DupTools())
    content, err = results(llm, 1)["tu_1"]
    assert content == ("добавлен f15; похожий факт уже есть: [f1] Вова болеет за Спартак, "
                       "если это одно и то же, обнови f1 и удали f15")
    assert not err


async def test_empty_chain_is_silence():
    res, tools, llm = await run(["сказать нечего"])
    assert tools.done == [] and res.chat_actions == 0 and res.notes == []
    assert len(llm.calls) == 1
    p = llm.calls[0]["messages"][0]["content"]
    assert "[f1] Вова болеет за Спартак" in p and "[120]" in p and "[123]" in p and "Спорят о матче" in p
    assert "«Бот»" in llm.calls[0]["system"]
    assert {t["name"] for t in llm.calls[0]["tools"]} == {
        "answer", "message", "react", "remember_add", "remember_update", "remember_delete"}


async def test_send_error_goes_to_model_without_note():
    res, tools, llm = await run([[("message", {"text": "привет"})]], FakeTools(fail_send=True))
    content, err = results(llm, 1)["tu_1"]
    assert err and content == "не отправилось: сеть отвалилась"
    assert res.chat_actions == 0 and res.notes == []


async def test_max_turns_guard():
    turns = [[("react", {"message_id": "123", "emoji": "👍"})]] * 5
    llm = FakeLLM({"responder": turns})
    tools = FakeTools()
    res = await run_responder(llm, "smart", SUMMARY, [], MSGS, "Бот", tools, max_turns=3)
    assert len(llm.calls) == 3 and res.chat_actions == 3
    assert res.notes and "3" in res.notes[-1]


async def test_api_error_mid_chain_keeps_done_actions():
    tools = FakeTools()
    llm = FakeLLM({"responder": [[("message", {"text": "щас"})], RuntimeError("500")]})
    with pytest.raises(StepFailed) as e:
        await run_responder(llm, "smart", SUMMARY, [], MSGS, "Бот", tools)
    assert tools.done == [("message", None, "щас")]
    assert len(e.value.calls) >= 2  # первый ход + провалившийся
