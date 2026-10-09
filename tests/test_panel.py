"""Панель: сводки из событий настоящего цикла (FakeLLM, без сети) и живой режим приложения."""

import asyncio
from datetime import UTC, datetime, timedelta

from tests.fakes import FakeLLM
from tgbot import events
from tgbot.config import Settings
from tgbot.memory.long_term import HashEmbedder, LongTermMemory
from tgbot.memory.short_term import ShortTermMemory
from tgbot.models import Message, Trigger, TriggerKind
from tgbot.orchestrator import Orchestrator
from tgbot.panel import CycleFeed, PanelApp, SessionView, render_cycle, trigger_label
from tgbot.storage import Store

T0 = datetime(2026, 10, 9, 12, 0, tzinfo=UTC)
PASS, SKIP = {"decision": "pass"}, {"decision": "skip"}


class FakeChat:
    def __init__(self):
        self._id = 1000

    async def answer(self, reply_to, text):
        self._id += 1
        return Message(str(self._id), "Бот", text, T0, reply_to=reply_to, is_bot=True)

    async def message(self, text):
        return await self.answer(None, text)

    async def react(self, msg_id, emoji):
        pass


def make(tmp_path, llm):
    s = Settings()
    store = Store(":memory:")
    for i, (who, text) in enumerate([("Вова", "сегодня матч"), ("Тимур", "ЦСКА порвёт"), ("Вова", "бот, кто выиграет?")]):
        store.add_message(Message(str(i + 1), who, text, T0 + timedelta(seconds=i)))
    ltm = LongTermMemory(store, HashEmbedder(), s)
    ltm.add("Вова болеет за Спартак")
    return Orchestrator(s, store, ShortTermMemory(store, s), ltm, llm, FakeChat(), tmp_path), store


def trig(kind=TriggerKind.BURST_PAUSE, pause=17.0, n=3, start="1"):
    return Trigger(kind, T0 + timedelta(seconds=20), chain_start_id=start, chain_len=n, pause_s=pause)


def answered_llm():
    return FakeLLM({
        "filter": [PASS],
        "queries": [{"queries": ["Вова болеет", "матч"]}],
        "responder": [{"actions": [
            {"action": "answer", "id": "3", "text": "ставлю на ничью"},
            {"action": "react", "id": "2", "text": "🤔"},
            {"action": "remember_add", "id": "", "text": "Тимур болеет за ЦСКА"},
            {"action": "answer", "id": "999", "text": "мимо"},
        ]}],
    })


async def run_with_feed(tmp_path, llm, *triggers):
    feed = CycleFeed()
    unsubscribe = events.subscribe(feed.apply)
    try:
        orch, store = make(tmp_path, llm)
        for t in triggers:
            await orch.run_cycle(t)
    finally:
        unsubscribe()
    return feed, store


def test_trigger_label():
    assert trigger_label(trig()) == "пауза 17 с"
    assert trigger_label(trig(TriggerKind.BURST_N, None, 15)) == "15 подряд"
    assert trigger_label(trig(TriggerKind.AFTER_SILENCE, 2400)) == "после тишины 40 мин"
    assert trigger_label(trig(TriggerKind.AFTER_SILENCE, None)) == "первое сообщение"


async def test_feed_builds_answered_cycle(tmp_path):
    feed, _ = await run_with_feed(tmp_path, answered_llm(), trig())
    [c] = feed.cycles
    assert c.trigger == "пауза 17 с" and c.status == "ok"
    assert [m.id for m in c.messages] == ["1", "2", "3"] and c.new_ids == {"1", "2", "3"}
    assert c.memory is None and c.passed is True
    assert c.filter.model == "claude-haiku-5-5" and not c.filter.running and c.filter.error is None
    assert c.queries == ["Вова болеет", "матч"] and "Вова болеет за Спартак" in c.facts
    assert [(a.kind, a.text) for a in c.actions] == [
        ("answer", "ставлю на ничью"), ("react", "🤔"), ("remember", "«Тимур болеет за ЦСКА»"),
        ("skipped", "answer: сообщение 999 не найдено"),
    ]
    assert c.actions[0].target.text == "бот, кто выиграет?" and c.actions[1].target.author == "Тимур"
    assert [x.step for x in c.calls] == ["filter", "queries", "responder"]
    assert c.cost_usd is not None and c.tokens > 0
    assert feed.now_step == ""
    render_cycle(c)  # рисуется без ошибок


async def test_feed_silent_and_failed_cycles(tmp_path):
    feed, _ = await run_with_feed(tmp_path, FakeLLM({"filter": [SKIP, "{битый", "снова битый"]}), trig(), trig())
    silent, failed = feed.cycles
    assert silent.status == "silent" and silent.passed is False and silent.queries_agent is None
    assert failed.status == "error" and failed.filter.error and failed.passed is None
    assert len(failed.calls) == 2  # обе попытки видны в окне промптов
    render_cycle(failed)


async def test_feed_memory_agent_and_running_step(tmp_path):
    llm = FakeLLM({"memory": [{"new_pinned_id": "3", "summary": "Спорят о матче (9 окт 15:00)."}], "filter": [SKIP]})
    feed = CycleFeed()
    seen_steps = []

    def spy(e):
        feed.apply(e)
        if isinstance(e, events.StepStarted):
            seen_steps.append(feed.now_step)

    unsubscribe = events.subscribe(spy)
    try:
        orch, store = make(tmp_path, llm)
        orch.s.memory_max_messages = 2  # три сообщения в разговоре — порог сработает
        await orch.run_cycle(trig(start="3"))  # свежая цепочка — только последнее сообщение
    finally:
        unsubscribe()
    [c] = feed.cycles
    assert seen_steps == ["агент-память · claude-haiku-5-5", "фильтр · claude-haiku-5-5"]
    assert c.memory_reason == "в текущем разговоре 3 сообщения"
    assert c.memory_description.startswith("закреплённое сдвинуто на 2 сообщения")
    assert c.summary == "Спорят о матче (9 окт 15:00)." and [m.id for m in c.messages] == ["3"]


async def test_panel_live_mode(tmp_path):
    started = asyncio.Event()
    orch, store = make(tmp_path, FakeLLM({"filter": [SKIP, SKIP, SKIP]}))

    async def bot():
        started.set()
        await asyncio.Event().wait()  # бот работает, пока панель открыта

    app = PanelApp([], SessionView(datetime.now(UTC)), bot=bot)
    async with app.run_test(size=(150, 40)) as pilot:
        await asyncio.wait_for(started.wait(), 2)
        await orch.run_cycle(trig())
        await orch.run_cycle(trig(TriggerKind.BURST_N, None, 15))
        await pilot.pause()
        table = app.query_one("#left")
        assert table.row_count == 2
        assert app.selected() is app.cycles[-1]  # курсор держится на самом свежем
        await pilot.press("down")  # ушли на старый цикл
        assert app.selected() is app.cycles[0]
        await orch.run_cycle(trig())
        await pilot.pause()
        assert table.row_count == 3 and app.selected() is app.cycles[0]  # выбор не сбился
        status = str(app.query_one("#status").render())
        assert "циклов 3" in status and "ждёт сообщений" in status
    assert events._subscribers == []  # панель отписалась при закрытии


async def test_panel_survives_bot_crash():
    async def bot():
        raise RuntimeError("нет сети")

    app = PanelApp([], SessionView(datetime.now(UTC)), bot=bot)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.pause()
        assert app.is_running  # панель осталась открытой, ошибка — в уведомлении
        assert any("нет сети" in str(n.message) for n in app._notifications)
