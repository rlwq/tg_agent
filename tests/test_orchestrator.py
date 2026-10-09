"""Цикл целиком: фейковые LLM и чат, настоящие хранилище, память и логи."""

import asyncio
import json
import re
from datetime import UTC, datetime, timedelta

from tgbot.config import Settings
from tgbot.memory.long_term import HashEmbedder, LongTermMemory
from tgbot.memory.short_term import ShortTermMemory
from tgbot.models import Message, Trigger, TriggerKind
from tgbot.orchestrator import Orchestrator
from tgbot.storage import Store
from tests.fakes import FakeLLM

T0 = datetime(2026, 10, 8, 18, 40, tzinfo=UTC)
CONVERSATION = "сегодня матч Спартак ЦСКА\nЦСКА порвёт\nбот, кто выиграет?"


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
        if self.fail:
            raise RuntimeError("сеть отвалилась")
        self.sent.append(("react", emoji, msg_id))

    def _send(self, kind, text, reply_to):
        if self.fail:
            raise RuntimeError("сеть отвалилась")
        self._id += 1
        self.sent.append((kind, text, reply_to))
        return Message(str(self._id), "Бот", text, T0, reply_to=reply_to, is_bot=True)


def make(tmp_path, llm, chat=None, **settings):
    s = Settings(**settings)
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
    orch = Orchestrator(s, store, ShortTermMemory(store, s), ltm, llm, chat or FakeChat(), tmp_path)
    return orch, store, ltm


def trig(kind=TriggerKind.BURST_PAUSE, chain_start_id="1"):
    return Trigger(kind, T0 + timedelta(seconds=20), chain_start_id=chain_start_id, chain_len=3, pause_s=17)


def act(action, id="", text=""):
    return {"action": action, "id": id, "text": text}


def body(block):
    """Строки блока без заголовка и «итого»."""
    return block.splitlines()[1:-1]


def details(tmp_path, n=1):
    return json.loads((tmp_path / "details" / f"{n}.json").read_text(encoding="utf-8"))


PASS = {"decision": "pass"}
SKIP = {"decision": "skip"}


# ---------- полный цикл ----------


async def test_full_cycle(tmp_path):
    llm = FakeLLM({
        "filter": [PASS],
        "queries": [{"queries": ["Вова", "ЦСКА"]}],
        "responder": [{"actions": [
            act("react", "2", "🤔"),
            act("answer", "3", "Ставлю на ничью"),
            act("remember_add", text="Вова спорит с Тимуром о матчах"),
            act("answer", "999", "ещё"),
            act("react", "1001", "👍"),
        ]}],
    }, strict=True)
    chat = FakeChat()
    orch, store, ltm = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())

    # агент-память не запускался: порог не достигнут
    assert llm.steps() == ["filter", "queries", "responder"]
    assert [c["model"] for c in llm.calls] == ["claude-haiku-5-5", "claude-haiku-5-5", "claude-opus-5-5"]
    assert chat.sent == [("react", "🤔", "2"), ("answer", "Ставлю на ничью", "3"), ("react", "👍", "1001")]
    assert store.get_message("1001").is_bot  # ответ бота попал в журнал
    assert any(f.text == "Вова спорит с Тимуром о матчах" for f in ltm.search("спорит матч"))

    lines = body(block)
    assert lines[2].startswith("поиск        2 факта: ")  # порядок найденного не важен
    lines[2] = "поиск"
    assert lines == [
        "фильтр       дальше",
        "запросы      «Вова», «ЦСКА»",
        "поиск",
        "ответчик     react 🤔 → Тимур «ЦСКА порвёт»",
        "             answer → Вова «бот, кто выиграет?»",
        "             «Ставлю на ничью»",
        "запомнить    + «Вова спорит с Тимуром о матчах»",
        "ответчик     поправка: answer: сообщение 999 не найдено",
        "             react 👍 → Бот «Ставлю на ничью»",
    ]
    assert re.fullmatch(r"итого        \d+\.\d с · \S+ токенов · \$\d+\.\d+ · подробно: details/1\.json",
                        block.splitlines()[-1])

    d = details(tmp_path)
    assert [s["step"] for s in d["steps"]] == ["filter", "queries", "responder"]
    assert d["data"]["search"]["queries"] == ["Вова", "ЦСКА"]
    assert {f["id"] for f in d["data"]["search"]["found"]} == {"f1", "f2"}
    assert d["cost_usd"] > 0

    # ответчик видит найденные факты, память о чате отдельной (кешируемой) частью и все сообщения как новые
    parts = llm.calls[2]["parts"]
    assert parts[0] == "Память о чате:\n(пусто)"
    assert "[f1] Вова болеет за Спартак" in parts[1] and "[f2] Тимур болеет за ЦСКА" in parts[1]
    assert parts[1].split("Необработанные сообщения:\n")[1].count("\n[") == 3  # все 3 сообщения


async def test_silent_responder(tmp_path):
    llm = FakeLLM({"filter": [PASS], "queries": [{"queries": ["матч"]}], "responder": [{"actions": []}]})
    chat = FakeChat()
    orch, _, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert "ответчик     молчим" in block and "запомнить" not in block
    assert chat.sent == []


# ---------- агент-память ----------


async def test_memory_agent_runs_first_by_threshold(tmp_path):
    llm = FakeLLM({
        "memory": [{"new_pinned_id": "2", "summary": "8 окт 18:40 Вова сказал, что сегодня матч"}],
        "filter": [SKIP],
    })
    orch, store, _ = make(tmp_path, llm, memory_max_messages=2, memory_keep_messages=5, memory_max_words=100)
    block = await orch.run_cycle(trig(chain_start_id="3"))

    assert llm.steps() == ["memory", "filter"]
    assert store.get_state("pinned_id") == "2"
    assert store.get_state("summary") == "8 окт 18:40 Вова сказал, что сегодня матч"
    assert "не больше 5 сообщений" in llm.calls[0]["system"] and "не больше 100 слов" in llm.calls[0]["system"]
    assert "Память:\n(пусто)" in llm.calls[0]["prompt"]
    assert "сегодня матч Спартак ЦСКА" not in llm.calls[1]["prompt"]  # фильтр видит сокращённый разговор
    assert body(block) == [
        "агент-память закреплённое сдвинуто на 1 сообщение · память 8 слов",
        "             повод: в текущем разговоре 3 сообщения",
        "фильтр       молчим",
    ]
    assert "подробно: details/1.json" in block  # с агентом-памятью цикл не сжимается до двух строк


async def test_memory_agent_clamped_to_chain_and_summary_to_responder(tmp_path):
    llm = FakeLLM({
        "memory": [{"new_pinned_id": "3", "summary": "Матч Спартак — ЦСКА"}],
        "filter": [PASS],
        "queries": [{"queries": ["матч"]}],
        "responder": [{"actions": []}],
    })
    orch, store, _ = make(tmp_path, llm, memory_max_tokens=5)
    block = await orch.run_cycle(trig(chain_start_id="2"))
    assert store.get_state("pinned_id") == "2"
    assert "агент-память закреплённое сдвинуто на 1 сообщение · память 4 слова (прижато к началу свежей цепочки)" in block
    assert "повод: текущий разговор ≈" in block
    assert llm.calls[-1]["parts"][0] == "Память о чате:\nМатч Спартак — ЦСКА"


async def test_memory_agent_failure_keeps_going(tmp_path):
    llm = FakeLLM({
        "memory": [RuntimeError("500")],
        "filter": [PASS],
        "queries": [{"queries": ["матч"]}],
        "responder": [{"actions": [act("react", "3", "👍")]}],
    })
    chat = FakeChat()
    orch, store, _ = make(tmp_path, llm, chat, memory_max_messages=2)
    block = await orch.run_cycle(trig())
    assert body(block)[0] == "агент-память ОШИБКА · ошибка API: RuntimeError: 500 · разговор не сокращён"
    assert store.get_state("pinned_id") is None
    assert chat.sent == [("react", "👍", "3")]
    assert [s["step"] for s in details(tmp_path)["steps"]][0] == "memory"


# ---------- фильтр ----------


async def test_skip_is_two_lines(tmp_path):
    llm = FakeLLM({"filter": [SKIP]})
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    lines = block.strip().splitlines()
    assert len(lines) == 2
    assert re.fullmatch(r"фильтр       молчим · \d+\.\d с · \$\d\.\d{4}", lines[1])
    assert llm.steps() == ["filter"]
    assert details(tmp_path)["steps"][0]["step"] == "filter"


async def test_filter_broken_json_twice_means_silence(tmp_path):
    llm = FakeLLM({"filter": ["{не json", "опять не json"]})
    chat = FakeChat()
    orch, _, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert body(block)[0].startswith("фильтр       ОШИБКА · невалидный JSON")
    assert body(block)[0].endswith(" · молчим")
    assert chat.sent == [] and llm.steps() == ["filter", "filter"]
    assert len(details(tmp_path)["steps"]) == 2


# ---------- агент-запросы и поиск ----------


async def test_queries_line_shows_three_and_count(tmp_path):
    llm = FakeLLM({
        "filter": [PASS],
        "queries": [{"queries": ["Вова", "Тимур", "Спартак", "ЦСКА", "матч"]}],
        "responder": [{"actions": []}],
    })
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    assert "запросы      «Вова», «Тимур», «Спартак», +2" in block
    assert "до 8 запросов" in llm.calls[1]["system"]  # queries_max по умолчанию


async def test_queries_failure_falls_back_to_conversation(tmp_path):
    llm = FakeLLM({"filter": [PASS], "queries": [RuntimeError("500")], "responder": [{"actions": []}]})
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    assert "запросы      ОШИБКА · ошибка API: RuntimeError: 500 · ищем по тексту разговора" in block
    assert "поиск        2 факта" in block
    assert llm.steps() == ["filter", "queries", "responder"]
    assert details(tmp_path)["data"]["search"]["queries"] == [CONVERSATION]


async def test_empty_queries_fall_back_to_conversation(tmp_path):
    llm = FakeLLM({"filter": [PASS], "queries": [{"queries": ["", "  "]}], "responder": [{"actions": []}]})
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    assert "запросы      нечего искать" in block
    assert details(tmp_path)["data"]["search"]["queries"] == [CONVERSATION]


async def test_search_per_query_dedup_and_cap(tmp_path):
    llm = FakeLLM({
        "filter": [PASS, PASS],
        "queries": [{"queries": ["Вова Спартак", "Тимур ЦСКА", "болеет"]}, {"queries": ["Тимур ЦСКА", "Вова Спартак"]}],
        "responder": [{"actions": []}, {"actions": []}],
    })
    orch, store, ltm = make(tmp_path, llm, search_per_query_k=1, search_k=10)
    ltm.add("Полина любит горные лыжи")
    await orch.run_cycle(trig())
    found = details(tmp_path, 1)["data"]["search"]["found"]
    assert [f["text"] for f in found][:2] == ["Вова болеет за Спартак", "Тимур болеет за ЦСКА"]
    assert len({f["id"] for f in found}) == len(found)  # без повторов

    orch.s.search_k = 1
    store.add_message(Message("4", "Тимур", "ну?", T0 + timedelta(seconds=5)))
    block = await orch.run_cycle(trig())
    assert "поиск        1 факт: «Тимур болеет за ЦСКА»" in block  # первый запрос — первым
    assert "[f2] Тимур болеет за ЦСКА" in llm.calls[-1]["prompt"] and "[f1]" not in llm.calls[-1]["prompt"]


async def test_search_nothing_found(tmp_path):
    llm = FakeLLM({"filter": [PASS], "queries": [{"queries": ["матч"]}], "responder": [{"actions": []}]})
    orch, store, ltm = make(tmp_path, llm)
    ltm.delete("f1")
    ltm.delete("f2")
    block = await orch.run_cycle(trig())
    assert "поиск        ничего не найдено" in block
    assert "Известные факты (с id):\n(нет)" in llm.calls[-1]["prompt"]


# ---------- ответчик и долгая память ----------


async def test_remember_actions_log(tmp_path):
    llm = FakeLLM({
        "filter": [PASS],
        "queries": [{"queries": ["Вова", "Тимур"]}],
        "responder": [{"actions": [
            act("remember_add", text="Вова болеет за Спартака"),  # почти дубль f1 → замена
            act("remember_update", "f2", "Тимур болеет за ЦСКА с детства"),
            act("remember_delete", "f1"),
            act("remember_add", text="Марина печёт торты по выходным"),
        ]}],
    })
    orch, store, ltm = make(tmp_path, llm, duplicate_threshold=0.9)  # шкала фейковых эмбеддингов своя
    block = await orch.run_cycle(trig())
    assert body(block)[3:] == [
        "ответчик     молчим",
        "запомнить    ~ f1 «Вова болеет за Спартака» (было «Вова болеет за Спартак»)",
        "             ~ f2 «Тимур болеет за ЦСКА с детства»",
        "             − «Вова болеет за Спартака»",
        "             + «Марина печёт торты по выходным»",
    ]
    assert [f.text for f, _ in store.all_facts()] == ["Тимур болеет за ЦСКА с детства", "Марина печёт торты по выходным"]


async def test_send_error_is_logged_and_rest_runs(tmp_path):
    llm = FakeLLM({
        "filter": [PASS],
        "queries": [{"queries": ["матч"]}],
        "responder": [{"actions": [act("message", text="привет"), act("remember_add", text="Вова ждёт матча")]}],
    })
    orch, store, ltm = make(tmp_path, llm, FakeChat(fail=True))
    block = await orch.run_cycle(trig())
    assert body(block)[3:] == [
        "ответчик     молчим",
        "отправка     ОШИБКА · message: RuntimeError: сеть отвалилась",
        "запомнить    + «Вова ждёт матча»",
    ]
    assert store.get_message("1001") is None


async def test_responder_api_error(tmp_path):
    llm = FakeLLM({"filter": [PASS], "queries": [{"queries": ["матч"]}], "responder": [RuntimeError("500")]})
    chat = FakeChat()
    orch, _, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert body(block)[-1] == "ответчик     ОШИБКА · ошибка API: RuntimeError: 500 · молчим"
    assert chat.sent == []
    assert details(tmp_path)["steps"][-1]["error"].startswith("ошибка API")


# ---------- несколько циклов ----------


async def test_triggers_during_cycle_merge_into_one_rerun(tmp_path):
    gate = asyncio.Event()

    class SlowLLM(FakeLLM):
        async def _complete(self, *a, **kw):
            if a[0] == "filter" and len(self.calls) == 0:
                await gate.wait()
            return await super()._complete(*a, **kw)

    llm = SlowLLM({"filter": [SKIP, SKIP, SKIP]})
    orch, store, _ = make(tmp_path, llm)
    orch.fire(trig())
    await asyncio.sleep(0)
    orch.fire(trig(TriggerKind.BURST_N))
    orch.fire(trig(TriggerKind.AFTER_SILENCE))
    gate.set()
    await orch.wait_idle()
    assert llm.steps() == ["filter", "filter"]  # три триггера → цикл и один перезапуск
    assert store.get_state("cycle_n") == 2
    assert "триггер: первое сообщение после молчания" in (tmp_path / "readable.log").read_text(encoding="utf-8")  # вид — последнего


def test_merge_triggers():
    a = Trigger(TriggerKind.AFTER_SILENCE, T0, chain_start_id="5", chain_len=2)
    b = Trigger(TriggerKind.BURST_N, T0, chain_start_id="7", chain_len=15)
    m = Orchestrator._merge(a, b)
    assert m.kind == TriggerKind.BURST_N and m.chain_start_id == "5" and m.chain_len == 17
    assert Orchestrator._merge(None, b) is b
    m = Orchestrator._merge(Trigger(TriggerKind.BURST_PAUSE, T0), b)
    assert m.kind == TriggerKind.BURST_N and m.chain_start_id == "7"


async def test_filter_sees_only_new_messages_as_unprocessed(tmp_path):
    llm = FakeLLM({"filter": [SKIP, SKIP, SKIP]})
    orch, store, _ = make(tmp_path, llm)
    await orch.run_cycle(trig())
    assert store.get_state("last_seen_id") == "3"
    store.add_message(Message("4", "Тимур", "ставлю на ЦСКА", T0 + timedelta(seconds=10), reply_to="3"))
    await orch.run_cycle(trig())
    await orch.run_cycle(trig())

    first = llm.calls[0]["prompt"].split("Необработанные сообщения:\n")[1]
    current, new = llm.calls[1]["prompt"].split("Необработанные сообщения:\n")
    assert "бот, кто выиграет?" in first  # в первом цикле все сообщения необработанные
    assert "бот, кто выиграет?" in current and "ставлю на ЦСКА" not in current
    assert new == "18:40 Тимур: ставлю на ЦСКА → Вова: бот, кто выиграет?"
    assert llm.calls[2]["prompt"].endswith("Необработанные сообщения:\n(сообщений нет)")
    assert store.get_state("last_seen_id") == "4"


async def test_cycle_failure_is_contained(tmp_path):
    class BrokenStm(ShortTermMemory):
        def memory_reason(self):
            raise RuntimeError("база упала")

    llm = FakeLLM({"filter": [SKIP]})
    orch, store, _ = make(tmp_path, llm)
    orch.stm = BrokenStm(store, orch.s)
    orch.fire(trig())
    await orch.wait_idle()  # цикл упал целиком, но цикл-обработчик не падает
    assert llm.calls == [] and orch._running is False


async def test_bot_replies_are_not_unprocessed_next_cycle(tmp_path):
    # ответ бота пишется в журнал после подсчёта необработанных: следующий цикл не должен принять его за новое
    llm = FakeLLM({
        "filter": [PASS, SKIP],
        "queries": [{"queries": []}],
        "responder": [{"actions": [act("answer", "3", "Ставлю на ничью")]}],
    })
    orch, store, _ = make(tmp_path, llm)
    await orch.run_cycle(trig())
    assert store.get_message("1001").is_bot
    await orch.run_cycle(trig())
    second = llm.calls[-1]["prompt"]
    assert second.endswith("Необработанные сообщения:\n(сообщений нет)")
    assert "Бот: Ставлю на ничью" in second.split("Необработанные сообщения:")[0]  # но в разговоре виден


async def test_fallback_search_gets_full_fact_limit(tmp_path):
    # без запросов ищем по тексту разговора одним запросом: ему весь search_k, а не search_per_query_k
    llm = FakeLLM({"filter": [PASS], "queries": [{"queries": []}], "responder": [{"actions": []}]})
    orch, _, ltm = make(tmp_path, llm, search_per_query_k=1, search_k=10)
    for i in range(4):
        ltm.add(f"Вова и Тимур спорят о матче, факт {i}")
    await orch.run_cycle(trig())
    found = json.loads((tmp_path / "details" / "1.json").read_text())["data"]["search"]["found"]
    assert len(found) == 6  # все факты, а не один
