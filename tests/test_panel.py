"""Панель и журнал циклов: сводки из событий настоящего цикла (FakeLLM, без сети), запись и чтение журнала,
живой режим приложения."""

import asyncio
import json
from datetime import UTC, datetime, timedelta

from tests.fakes import FakeLLM
from tgbot import events
from tgbot.config import Settings
from tgbot.journal import CycleFeed, CycleJournal, cycle_from_dict, cycle_to_dict, trigger_label
from tgbot.memory.world import HashEmbedder, WorldMemory
from tgbot.memory.short_term import ShortTermMemory
from tgbot.models import Message, Trigger, TriggerKind
from tgbot.orchestrator import Orchestrator
from textual.widgets import TabbedContent

from tgbot.panel import PanelApp, render_cycle, when_label
from tgbot.storage import Store

T0 = datetime(2026, 10, 9, 12, 0, tzinfo=UTC)
PASS, SKIP = {"decision": "pass"}, {"decision": "skip"}
NOTHING = {"changes": []}


class FakeChat:
    def __init__(self, fail: bool = False):
        self._id = 1000
        self.fail = fail

    async def answer(self, reply_to, text):
        if self.fail:
            raise RuntimeError("сеть отвалилась")
        self._id += 1
        return Message(str(self._id), "Бот", text, T0, reply_to=reply_to, is_bot=True)

    async def message(self, text):
        return await self.answer(None, text)

    async def photo(self, file_id):
        return b"JPEG"

    async def typing(self):
        self.typed = getattr(self, "typed", 0) + 1

    async def react(self, msg_id, emoji):
        pass


def make(tmp_path, llm, chat=None, **settings):
    s = Settings(**settings)
    store = Store(":memory:")
    for i, (who, text) in enumerate([("Вова", "сегодня матч"), ("Тимур", "ЦСКА порвёт"), ("Вова", "бот, кто выиграет?")]):
        store.add_message(Message(str(i + 1), who, text, T0 + timedelta(seconds=i)))
    world_memory = WorldMemory(store, HashEmbedder(), s)
    world_memory.add("Вова болеет за Спартак")
    orch = Orchestrator(s, store, ShortTermMemory(store, s), world_memory, llm, chat or FakeChat(), tmp_path)
    return orch, store


def rendered_cycle(c) -> str:
    from rich.console import Console

    console = Console(record=True, width=150)
    console.print(render_cycle(c))
    return console.export_text()


def rendered(widget) -> str:
    """Текст, который виджет показывает (Static с rich-объектом)."""
    from rich.console import Console

    console = Console(record=True, width=150)
    console.print(widget.content)
    return console.export_text()


def trig(kind=TriggerKind.BURST_PAUSE, pause=17.0, n=3, start="1"):
    return Trigger(kind, T0 + timedelta(seconds=20), chain_start_id=start, chain_len=n, pause_s=pause)


def answered_llm():
    return FakeLLM({
        "filter": [PASS],
        "associations": [{"queries": ["Вова болеет", "матч"]}],
        "responder": [{"actions": [
            {"action": "answer", "id": "3", "text": "ставлю на ничью"},
            {"action": "react", "id": "2", "text": "🤔"},
            {"action": "answer", "id": "999", "text": "мимо"},
        ]}],
        "chronicler": [{"changes": [
            {"action": "add", "fact": 0, "text": "Тимур болеет за ЦСКА"},
            {"action": "update", "fact": 1, "text": "Вова болеет за Спартак с детства"},
            {"action": "delete", "fact": 7, "text": ""},
        ]}],
    })


async def run_with_feed(tmp_path, llm, *triggers, **kw):
    feed = CycleFeed()
    unsubscribe = events.subscribe(feed.apply)
    try:
        orch, store = make(tmp_path, llm, **kw)
        for t in triggers:
            await orch.run_cycle(t)
    finally:
        unsubscribe()
    return feed, store


def test_trigger_and_time_labels():
    assert trigger_label(trig()) == "пауза 17 с"
    assert trigger_label(trig(TriggerKind.BURST_N, None, 15)) == "15 подряд"
    assert trigger_label(trig(TriggerKind.AFTER_SILENCE, 2400)) == "после тишины 40 мин"
    assert trigger_label(trig(TriggerKind.AFTER_SILENCE, None)) == "первое сообщение"
    assert when_label(T0, now=T0 + timedelta(hours=2)) == "12:00:00"  # сегодня — только время (UTC в тестах)
    assert when_label(T0, now=T0 + timedelta(days=1)) == "9 окт 12:00"  # раньше — с датой


async def test_feed_builds_answered_cycle(tmp_path):
    feed, _ = await run_with_feed(tmp_path, answered_llm(), trig())
    [c] = feed.cycles
    assert c.trigger == "пауза 17 с" and c.status == "ok" and c.n == 1
    assert [m.id for m in c.messages] == ["1", "2", "3"] and c.message_ids == ["1", "2", "3"]
    assert c.new_ids == {"1", "2", "3"} and c.memory is None and c.passed is True
    assert c.filter.model == "claude-haiku-5-5" and not c.filter.running and c.filter.error is None
    assert c.tree[:2] == [("автор: Вова", ["Вова болеет за Спартак"]), ("автор: Тимур", [])]  # авторы — первыми
    assert ("Вова болеет", []) in c.tree  # запрос агента; его факт уже нашёлся по автору
    assert [(a.kind, a.text) for a in c.actions] == [
        ("answer", "ставлю на ничью"), ("react", "🤔"), ("skipped", "answer: сообщение 999 не найдено"),
    ]
    assert c.actions[0].target.text == "бот, кто выиграет?" and c.actions[1].target.author == "Тимур"
    assert c.chronicler.model == "claude-haiku-5-5" and not c.chronicler.running
    assert [(a.kind, a.text, a.old) for a in c.changes] == [
        ("add", "Тимур болеет за ЦСКА", None),
        ("update", "Вова болеет за Спартак с детства", "Вова болеет за Спартак"),
        ("skipped", "delete: факта 7 нет в списке", None),
    ]
    assert sorted(x.step for x in c.calls) == ["associations", "chronicler", "filter", "responder"]
    out = rendered_cycle(c)
    assert "НЕ ПРОШЛО ПРОВЕРКУ" in out and "answer: сообщение 999 не найдено" in out
    assert "delete: факта 7 нет в списке" in out
    assert c.cost_usd is not None and c.tokens > 0 and c.duration_s is not None
    assert feed.now_step == "" and feed.by_n == {}  # законченный цикл больше не ждёт событий
    render_cycle(c)  # рисуется без ошибок


async def test_feed_statuses_silent_error_and_send_failure(tmp_path):
    feed, _ = await run_with_feed(tmp_path, FakeLLM({"filter": [SKIP, "{битый", "снова битый"]}), trig(), trig())
    silent, failed = feed.cycles
    assert silent.status == "silent" and silent.passed is False and silent.associations is None
    assert silent.chronicler is None  # skip: цикл окончен целиком
    assert failed.status == "error" and failed.filter.error and failed.passed is None
    assert len(failed.calls) == 2  # обе попытки видны в окне промптов
    render_cycle(silent)
    render_cycle(failed)

    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": []}], "chronicler": [RuntimeError("500")],
                   "responder": [{"actions": [{"action": "answer", "id": "3", "text": "ничья"}]}]})
    feed, _ = await run_with_feed(tmp_path, llm, trig(), chat=FakeChat(fail=True))
    [c] = feed.cycles
    assert c.status == "error" and c.actions[0].kind == "error" and "сеть отвалилась" in c.actions[0].text
    assert c.chronicler.error.startswith("ошибка API")
    render_cycle(c)
    assert [q for q, _ in c.tree][:2] == ["автор: Вова", "автор: Тимур"]
    assert len(c.tree) == 2  # запросов нет: ищем только по авторам, весь разговор запросом не идёт


async def test_feed_chat_memory_and_running_step(tmp_path):
    llm = FakeLLM({"chat_memory": [{"new_pinned_id": "3", "summary": "Спорят о матче (9 окт 15:00)."}], "filter": [SKIP]})
    feed = CycleFeed()
    seen_steps = []

    def spy(e):
        feed.apply(e)
        if isinstance(e, events.StepStarted):
            seen_steps.append(feed.now_step)

    unsubscribe = events.subscribe(spy)
    try:
        orch, store = make(tmp_path, llm, memory_max_messages=2)  # три сообщения в разговоре — порог сработает
        await orch.run_cycle(trig(start="3"))  # свежая цепочка — только последнее сообщение
    finally:
        unsubscribe()
    [c] = feed.cycles
    assert seen_steps == ["агент памяти о чате", "агент-фильтр"]
    assert c.memory_reason == "в текущем разговоре 3 сообщения"
    assert (c.memory_cut, c.memory_left, c.memory_words) == (2, 1, 6)
    # цикл показывает то, что видели его агенты: разговор и память о чате до сокращения
    assert c.summary == "" and [m.id for m in c.messages] == ["1", "2", "3"]
    render_cycle(c)


async def test_feed_and_journal_keep_what_vision_saw(tmp_path):
    llm = FakeLLM({"vision": [{"description": "кот в шарфе"}, RuntimeError("500")], "filter": [SKIP]})
    orch_feed = CycleFeed()
    unsubscribe = events.subscribe(orch_feed.apply)
    try:
        orch, store = make(tmp_path, llm)
        store.add_message(Message("4", "Вова", "[фото]", T0 + timedelta(seconds=3), photo="a"))
        store.add_message(Message("5", "Тимур", "[фото]", T0 + timedelta(seconds=4), photo="b"))
        await orch.run_cycle(trig())
    finally:
        unsubscribe()
    [c] = orch_feed.cycles
    assert c.vision is not None and c.vision.error and c.status == "error"
    assert [(a.kind, a.text, a.target.author) for a in c.seen][0] == ("seen", "кот в шарфе", "Вова")
    assert c.seen[1].kind == "error" and "500" in c.seen[1].text
    assert c.messages[3].text == "[фото: кот в шарфе]" and c.messages[4].text == "[фото]"
    render_cycle(c)
    back = cycle_from_dict(cycle_to_dict(c))
    assert [(a.kind, a.text, a.target_id) for a in back.seen] == [("seen", "кот в шарфе", "4"), ("error", c.seen[1].text, "5")]
    assert back.vision.error == c.vision.error
    render_cycle(back)  # цикл из журнала, сообщения ещё не подгружены


async def test_journal_writes_and_loads_cycles(tmp_path):
    journal = CycleJournal(tmp_path)
    unsubscribe = events.subscribe(journal.on_event)
    try:
        orch, store = make(tmp_path, answered_llm())
        await orch.run_cycle(trig())
        orch.llm.add("filter", SKIP)  # новых сообщений нет: только фильтр
        await orch.run_cycle(trig(TriggerKind.BURST_N, None, 15))
    finally:
        unsubscribe()
    lines = (tmp_path / "cycles.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and journal.feed.cycles == []  # в памяти журнал ничего не держит
    first = json.loads(lines[0])
    assert first["message_ids"] == ["1", "2", "3"] and "calls" not in first  # промпты — в details/, не здесь

    loaded = CycleJournal.load(tmp_path)
    assert [c.status for c in loaded] == ["ok", "silent"] and [c.trigger for c in loaded] == ["пауза 17 с", "15 подряд"]
    c = loaded[0]
    assert c.messages == [] and c.actions[0].target is None and c.actions[0].target_id == "3"  # подгрузятся из базы
    assert c.tree[0][1] == ["Вова болеет за Спартак"] and c.changes[1].old == "Вова болеет за Спартак"
    assert c.chronicler.model == "claude-haiku-5-5"
    assert cycle_to_dict(cycle_from_dict(first)) == first  # туда и обратно без потерь
    assert len(CycleJournal.load(tmp_path, limit=1)) == 1

    # панель подгружает сообщения из базы и промпты из details/<n>.json, когда цикл открыли
    app = PanelApp(loaded, store=store, logs_dir=tmp_path)
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        await pilot.press("down")
        assert app.selected() is c and [m.id for m in c.messages] == ["1", "2", "3"]
        assert c.actions[0].target.text == "бот, кто выиграет?"
        assert sorted(x.step for x in app._load_calls(c)) == ["associations", "chronicler", "filter", "responder"]


def test_old_journal_fact_actions_become_changes():
    # до летописца факты писал ответчик: такие строки журнала читаются как изменения памяти
    c = cycle_from_dict({"at": "2026-10-09T12:00:00+00:00", "trigger": "15 подряд", "actions": [
        {"kind": "answer", "text": "ок", "target_id": "3"},
        {"kind": "remember", "text": "Тимур болеет за ЦСКА"},
        {"kind": "update", "text": "новое", "old": "старое"},
    ]})
    assert [a.kind for a in c.actions] == ["answer"]
    assert [(a.kind, a.text, a.old) for a in c.changes] == [("add", "Тимур болеет за ЦСКА", None), ("update", "новое", "старое")]
    render_cycle(c)


def test_journal_skips_broken_lines(tmp_path):
    (tmp_path / "cycles.jsonl").write_text('не json\n{"at": "2026-10-09T12:00:00+00:00", "trigger": "15 подряд"}\n',
                                          encoding="utf-8")
    [c] = CycleJournal.load(tmp_path)
    assert c.trigger == "15 подряд" and c.status == "silent"
    assert CycleJournal.load(tmp_path / "нет такой папки") == []


async def test_panel_live_mode(tmp_path):
    started = asyncio.Event()
    orch, store = make(tmp_path, FakeLLM({"filter": [SKIP, SKIP, SKIP], "associations": [{"queries": []}],
                                          "chronicler": [NOTHING]}))

    async def bot():
        started.set()
        events.emit(events.BotStarted("Бот", "dacha_bot", -100, {"filter": "claude-haiku-5-5"}, 40))
        await asyncio.Event().wait()  # бот работает, пока панель открыта

    app = PanelApp([], bot=bot)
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
        kv = app.query_one("#admin-kv")
        assert str(kv.get_row("chat")[1]) == "-100"  # строка «чат» на вкладке «Админ»
    assert events._subscribers == []  # панель отписалась при закрытии


async def test_panel_survives_bot_crash():
    async def bot():
        raise RuntimeError("нет сети")

    app = PanelApp([], bot=bot)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.pause()
        assert app.is_running  # панель осталась открытой, ошибка — в уведомлении
        assert any("нет сети" in str(n.message) for n in app._notifications)


async def test_settings_tab_applies_and_saves(tmp_path):
    from textual.widgets import Select

    env = tmp_path / "models.env"
    env.write_text("# Модели\nFILTER_MODEL=claude-haiku-5-5\nFILTER_EFFORT=low\n", encoding="utf-8")
    s = Settings()
    app = PanelApp([], settings=s, env_dir=tmp_path)
    async with app.run_test(size=(150, 40)) as pilot:
        await pilot.press("2")
        await pilot.pause()
        assert app.query_one("#tabs").active == "models"
        app.query_one("#responder-model", Select).value = "claude-sonnet-5-5"
        app.query_one("#chronicler-effort", Select).value = "high"
        app.query_one("#filter-effort", Select).value = "по умолчанию"
        app.save_settings()
    assert (s.responder_model, s.chronicler_effort, s.filter_effort) == ("claude-sonnet-5-5", "high", "")
    text = env.read_text(encoding="utf-8")
    assert text.startswith("# Модели\n")  # остальное не тронуто
    assert "RESPONDER_MODEL=claude-sonnet-5-5" in text and "CHRONICLER_EFFORT=high" in text
    assert "FILTER_EFFORT=\n" in text and text.count("FILTER_MODEL=") == 1


async def test_prompts_tab_edits_and_saves(prompts_dir):
    from textual.widgets import DataTable, Static, TextArea

    from tgbot import prompts

    app = PanelApp([])
    async with app.run_test(size=(150, 40)) as pilot:
        await pilot.press("5")
        await pilot.pause()
        plist = app.query_one("#prompt-list", DataTable)
        system, template = app.query_one("#prompt-system", TextArea), app.query_one("#prompt-prompt", TextArea)
        assert app.query_one(TabbedContent).active == "prompts" and plist.row_count == len(prompts.AGENTS) == 6
        # первый агент открыт сразу: два поля друг над другом
        assert (system.text, template.text) == (prompts.text("vision", "system"), prompts.text("vision", "prompt"))
        assert system.region.y < template.region.y

        for _ in range(prompts.AGENTS.index("associations")):
            await pilot.press("down")
        await pilot.pause()
        assert (system.text, template.text) == (prompts.text("associations", "system"), prompts.text("associations", "prompt"))
        box = app.query_one("#prompt-box-system")
        assert str(box.border_title) == "агент-ассоциаций · системный промпт" and str(box.border_subtitle) == "без подстановок"
        assert "{summary} {messages} {new}" in str(app.query_one("#prompt-box-prompt").border_subtitle)
        assert not app._drafts  # открытие промптов правкой не считается

        # потерянная подстановка: не сохраняется ни одно поле, причина видна под редактором
        system.load_text(system.text + "\nвосьми хватит")
        template.load_text(template.text.replace("{new}", "") + "\nДоп. строка")
        await pilot.pause()
        assert set(app._drafts) == {("associations", "system"), ("associations", "prompt")}
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert "восьми" not in prompts.text("associations", "system")
        assert "Доп. строка" not in prompts.text("associations", "prompt")
        assert "промпт: потеряна подстановка: {new}" in str(app.query_one("#prompt-status", Static).render())

        # правки переживают уход к другому агенту и обратно
        await pilot.press("down")
        await pilot.pause()
        assert system.text == prompts.text("chronicler", "system")
        await pilot.press("up")
        await pilot.pause()
        assert "восьми" in system.text and template.text.endswith("Доп. строка")

        # «Отменить правки» возвращает тексты из файлов
        app.revert_prompt()
        await pilot.pause()
        assert system.text == prompts.text("associations", "system") and not app._drafts

        # корректная правка сохраняется в файлы и действует сразу
        system.load_text(system.text + "\nОтвечай быстро.")
        template.load_text(template.text + "\nДоп. строка")
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert not app._drafts
        assert prompts.text("associations", "system").endswith("Отвечай быстро.")
        assert prompts.text("associations", "prompt").endswith("Доп. строка")


async def test_admin_tab_admin_id_and_names(tmp_path):
    from textual.widgets import DataTable, Input

    env = tmp_path / "telegram.env"
    env.write_text("ADMIN_ID=\n", encoding="utf-8")
    s = Settings()
    store = Store(":memory:")
    store.add_message(Message("1", "Ignatik", "привет", T0, author_tag="a_ignat"))
    store.set_name("gleb_o", "Глеб")
    app = PanelApp([], store=store, settings=s, env_dir=tmp_path)
    async with app.run_test(size=(150, 40)) as pilot:
        await pilot.press("3")
        await pilot.pause()
        assert app.query_one("#tabs").active == "admin"
        assert app.query_one("#names", DataTable).row_count == 1
        kv = app.query_one("#admin-kv", DataTable)
        assert [r.value for r in kv.rows] == ["chat", "admin"]
        kv.move_cursor(row=1)
        await pilot.press("enter")  # окно правки админа
        await pilot.pause()
        app.screen.query_one("#edit-value", Input).value = "123456789"
        await pilot.press("enter")
        await pilot.pause()
        kv.move_cursor(row=0)
        await pilot.press("enter")  # чат: только в .env, применится после перезапуска
        await pilot.pause()
        app.screen.query_one("#edit-value", Input).value = "-1001"
        await pilot.press("enter")
        await pilot.pause()
        assert "после перезапуска" in str(kv.get_row("chat")[1]) and s.chat_id == 0
        await pilot.click("#names", offset=(11, 1))  # одиночный щелчок по имени — сразу окно правки
        await pilot.pause()
        assert type(app.screen).__name__ == "EditScreen"
        await pilot.press("escape")
        await pilot.pause()
        app.query_one("#name-tag", Input).value = "@A_Ignat"
        app.query_one("#name-value", Input).value = "Рыжий"
        app.set_name()
        await pilot.pause()
        names = app.query_one("#names", DataTable)
        assert names.row_count == 2 and store.get_message("1").author == "Рыжий"
        names.focus()
        names.move_cursor(row=0, column=1)  # имя @a_ignat — первый по алфавиту
        await pilot.press("enter")  # окно правки имени
        await pilot.pause()
        edit = app.screen.query_one("#edit-value", Input)
        assert edit.value == "Рыжий"
        edit.value = "Лёша"
        await pilot.press("enter")
        await pilot.pause()
        assert dict(store.names())["a_ignat"] == "Лёша" and store.get_message("1").author == "Лёша"
        names.move_cursor(row=0, column=0)  # ник: имя переезжает на новый ник
        await pilot.press("enter")
        await pilot.pause()
        app.screen.query_one("#edit-value", Input).value = "@b_ignat"
        await pilot.press("enter")
        await pilot.pause()
        assert dict(store.names()) == {"b_ignat": "Лёша", "gleb_o": "Глеб"}
        names.move_cursor(row=0, column=1)
        await pilot.press("enter")
        await pilot.pause()
        await pilot.click("#edit-delete")
        await pilot.pause()
        assert store.names() == [("gleb_o", "Глеб")]
    text = env.read_text(encoding="utf-8")
    assert s.admin_id == 123456789 and "ADMIN_ID=123456789" in text and "CHAT_ID=-1001" in text


async def test_memory_tab_lists_and_searches_facts():
    from textual.widgets import DataTable, Input

    s = Settings()
    store = Store(":memory:")
    world_memory = WorldMemory(store, HashEmbedder(), s)
    for text in ("Вова болеет за Спартак", "Тимур учится в НГУ", "У Вовы есть дача"):
        world_memory.add(text)
    store.set_state("summary", "10 окт 07:49 — Вечером бар.")
    app = PanelApp([], store=store, settings=s, world_memory=world_memory, conversation=5)
    async with app.run_test(size=(150, 40)) as pilot:
        await pilot.press("4")
        await app.workers.wait_for_complete()
        await pilot.pause()
        facts = app.query_one("#facts", DataTable)
        assert app.query_one("#tabs").active == "memory" and facts.row_count == 3
        app.query_one("#mem-search", Input).value = "Спартак"
        await app.workers.wait_for_complete()
        assert facts.row_count == 3  # набор фразы ничего не ищет, только «Найти»
        await pilot.click("#mem-find")
        await app.workers.wait_for_complete()
        await pilot.pause()
        row = facts.get_row_at(0)
        assert row[2] == "Вова болеет за Спартак" and float(str(row[1])) > 0  # первым — то, что нашёл бы бот
        assert "«Спартак»" in str(app.query_one("#mem-left").border_subtitle)
