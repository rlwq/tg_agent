"""TUI-панель бота (Textual): слева лента циклов, справа сводка выбранного цикла по агентам.

Сводки циклов (CycleView) и их журнал — в tgbot/journal.py. Панель только показывает: живые циклы собирает
из событий бота, прошлые берёт из журнала; сообщения прошлых циклов подгружает из базы, промпты —
из details/<номер>.json, только когда цикл открыли.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Awaitable, Callable

from datetime import datetime
from pathlib import Path

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.coordinate import Coordinate
from textual.widgets import Button, DataTable, Input, Label, Select, Static, TabbedContent, TabPane, TextArea

from tgbot import events
from tgbot.agents.common import day_month, local
from tgbot import prompts
from tgbot.config import AGENTS, EFFORTS, MODELS_ENV, TELEGRAM_ENV, Settings, write_env
from tgbot.journal import STEP_NAMES, ActionView, AgentRun, CallView, CycleFeed, CycleView
from tgbot.memory.short_term import plural
from tgbot.models import Message

log = logging.getLogger("tgbot")

# цвета макета
FG, DIM, HEAD, LINE = "#d6dfdc", "#6f8580", "#8fb3ad", "#2a3a40"
GO, ERR, RUN, ASK, BOT = "#6fd39a", "#f07a6e", "#e2b35c", "#7cc3e8", "#c9a2f0"
ZEBRA = "#152021"

MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")  # выбор модели во вкладке «Настройки»
DEFAULT_EFFORT = "по умолчанию"  # пустой effort в .env = уровень модели по умолчанию

STATUS_COLOR = {"ok": GO, "silent": DIM, "error": ERR, "running": RUN}
DONE_KINDS = ("answer", "message", "react")  # что ответчик сделал в чате; skipped и error — нет
FACT_KINDS = ("add", "update", "delete")  # что летописец сделал с памятью о мире


# ── сводка цикла ──


def _agent_header(name: str, run: AgentRun) -> Table:
    t = Table.grid(expand=True)
    t.add_column(ratio=1)
    t.add_column(justify="right")
    if run.running:
        meta = Text(f"{run.model} · думает…", style=RUN)
    else:
        meta = Text(f"{run.model} · {run.duration_s:.1f} с · ${run.cost_usd:.4f}", style=DIM)
    t.add_row(Text(name.upper(), style=f"bold {HEAD}"), meta)
    return t


def _box(title: str, body: RenderableType, color: str = LINE, title_color: str = HEAD) -> Panel:
    return Panel(body, title=Text(f" {title.upper()} ", style=f"bold {title_color}"), title_align="left",
                 border_style=color, padding=(0, 1))


def _two(left: RenderableType, right: RenderableType) -> Table:
    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(ratio=1)
    t.add_column(ratio=1)
    t.add_row(left, right)
    return t


def _who(m: Message | None) -> str:
    return "" if m is None else "Бот" if m.is_bot else m.author


class _Message:
    """Строка сообщения в контексте: полоска (у необработанных), время и текст. Полоска идёт по всем строкам
    переноса, а не только по первой: время и текст переносятся вместе, под временем — отступ."""

    GUTTER = 8  # полоска + «12:51» + два пробела

    def __init__(self, when: str, body: Text, new: bool):
        self.when, self.body, self.new = when, body, new

    def __rich_measure__(self, console, options):
        from rich.measure import Measurement
        return Measurement(self.GUTTER + 10, options.max_width)

    def __rich_console__(self, console, options):
        lines = self.body.wrap(console, max(10, options.max_width - self.GUTTER))
        for i, line in enumerate(lines):
            row = Text("▍" if self.new else " ", style=RUN)
            row.append(self.when if i == 0 else " " * len(self.when), style=DIM).append("  ")
            yield row.append_text(line)


def _messages(c: CycleView) -> RenderableType:
    """Время и текст, строки чередуют фон; новые (необработанные) отмечены полоской во всю высоту."""
    if not c.messages:
        return Text("(сообщений нет)", style=DIM)
    by_id = {m.id: m for m in c.messages}
    t = Table(box=None, show_header=False, show_edge=False, expand=True, padding=(0, 1, 0, 0),
              row_styles=[f"on {ZEBRA}", ""])
    t.add_column(ratio=1)
    for m in c.messages:
        new = m.id in c.new_ids
        body = Text(_who(m), style=BOT if m.is_bot else (FG if new else DIM))
        reply = by_id.get(m.reply_to) if m.reply_to else None
        if reply:
            body.append(f" → {_who(reply)}", style=DIM)
        body.append(": ", style=DIM).append(m.text, style=FG if new else DIM)
        t.add_row(_Message(f"{local(m.ts):%H:%M}", body, new))
    return t


def _quote(text: str, n: int = 80) -> str:
    text = " ".join(text.split())
    return f"«{text[: n - 1]}…»" if len(text) > n else f"«{text}»"


def _card(a: ActionView) -> Panel:
    # стиль у каждого куска свой: стиль базового Text переходит на всё, что дописано следом
    if a.kind == "answer":
        body = Text().append(f"на {_quote(a.target.text) if a.target else '(сообщение не найдено)'}\n", style=DIM)
        return _box(f"ответ → {_who(a.target)}", body.append(a.text, style=BOT), BOT, BOT)
    if a.kind == "message":
        return _box("сообщение в чат", Text(a.text, style=BOT), BOT, BOT)
    if a.kind == "react":
        on = f" на {_quote(a.target.text)}" if a.target else ""
        return _box(f"реакция → {_who(a.target)}", Text(f"{a.text}{on}", style=FG), BOT, BOT)
    if a.kind == "add":
        return _box("запомнил", Text(a.text, style=FG), ASK, ASK)
    if a.kind == "update":
        body = Text().append(f"{a.old}\n", style=f"{DIM} strike") if a.old else Text()
        return _box("исправил факт", body.append(a.text, style=FG), ASK, ASK)
    return _box("удалил факт", Text(a.text, style=f"{DIM} strike"), ASK, ASK)  # delete


def _rejected(items: list[ActionView]) -> list[Panel]:
    """Что модель попросила, а код не пропустил: чужой id, эмодзи не из Telegram, номер факта не из списка."""
    skipped = [a.text for a in items if a.kind == "skipped"]
    return [_box("не прошло проверку", Text("\n".join(skipped), style=RUN), RUN, RUN)] if skipped else []


def _tree(tree: list[tuple[str, list[str]]]) -> Text:
    out = Text()
    for i, (q, facts) in enumerate(tree):
        if i:
            out.append("\n")
        out.append("• ", style=DIM).append(q or "по тексту разговора", style=FG if q else DIM)
        for j, f in enumerate(facts):  # сплошная линия: ├ у всех, └ у последнего
            out.append("\n  " + ("└ " if j == len(facts) - 1 else "├ "), style=LINE).append(f, style=ASK)
        if not facts:
            out.append("\n  └ ", style=LINE).append("ничего нового", style=DIM)
    return out


class _Verdict:
    """Черта с решением посередине: слева правые полуштрихи «╶», справа левые «╴» — пунктир симметричен."""

    def __init__(self, text: str, color: str):
        self.text, self.color = text, color

    def __rich_console__(self, console, options):
        label = f"  {self.text}  "
        left = max(0, (options.max_width - len(label)) // 2)
        right = max(0, options.max_width - len(label) - left)
        yield (Text("╶" * left, style=self.color).append(label, style=f"bold {self.color}")
               .append("╴" * right, style=self.color))


def _verdict(text: str, color: str) -> _Verdict:
    return _Verdict(text, color)


def render_cycle(c: CycleView) -> RenderableType:
    parts: list[RenderableType] = []

    if c.vision:
        parts.append(_agent_header("Зрение", c.vision))
        for a in c.seen:
            who = a.target.author if a.target else "?"
            if a.kind == "error":
                parts.append(_box(f"фото · {who} · не описано", Text(a.text, style=ERR), ERR, ERR))
            else:
                parts.append(_box(f"фото · {who}", Text(a.text, style=FG)))
        parts.append(Text(""))

    if c.memory:
        parts.append(_agent_header("Агент памяти о чате", c.memory))
        if c.memory.error:
            parts.append(_box("ошибка", Text(c.memory.error, style=ERR), ERR, ERR))
        elif not c.memory.running:
            kv = Table.grid(padding=(0, 2))
            kv.add_column(style=DIM)
            kv.add_column(style=FG)
            kv.add_row("повод", c.memory_reason)
            kv.add_row("срезано", f"{c.memory_cut} {plural(c.memory_cut, 'сообщение', 'сообщения', 'сообщений')}, "
                                  f"в разговоре осталось {c.memory_left}")
            kv.add_row("память о чате", f"переписана, {c.memory_words} {plural(c.memory_words, 'слово', 'слова', 'слов')}")
            parts.append(kv)
        parts.append(Text(""))

    if c.filter:
        parts.append(_agent_header("Агент-фильтр", c.filter))
        words = len(c.summary.split())
        parts.append(_two(
            _box(f"сообщения в контексте · {len(c.messages)}", _messages(c)),
            _box(f"память о чате · {words} {plural(words, 'слово', 'слова', 'слов')}",
                 Text(c.summary or "(пусто)", style=FG)),
        ))
        if c.filter.error:
            parts.append(_verdict("ОШИБКА", ERR))
            parts.append(_box("ошибка", Text(c.filter.error, style=ERR), ERR, ERR))
        elif c.passed is True:
            parts.append(_verdict("ОДОБРЕНО", GO))
        elif c.passed is False:
            parts.append(_verdict("ОТКАЗАНО", ERR))

    if c.associations:
        parts.append(Text(""))
        parts.append(_agent_header("Агент-ассоциаций", c.associations))
        if c.associations.error:
            parts.append(_box("ошибка", Text(f"{c.associations.error}\nпоиск шёл только по авторам", style=ERR), ERR, ERR))
        if not c.associations.running:
            nq, nf = len(c.tree), sum(len(f) for _, f in c.tree)
            parts.append(_box(f"запросы → найдено · {nq} {plural(nq, 'запрос', 'запроса', 'запросов')}, "
                              f"{nf} {plural(nf, 'факт', 'факта', 'фактов')}", _tree(c.tree)))

    if c.responder:
        parts.append(Text(""))
        parts.append(_agent_header("Агент-ответчик", c.responder))
        if c.responder.error:
            parts.append(_box("ошибка", Text(c.responder.error, style=ERR), ERR, ERR))
        if not c.responder.running:
            done = [a for a in c.actions if a.kind in DONE_KINDS]
            failed = [a for a in c.actions if a.kind == "error"]
            parts += [_card(a) for a in done]
            if c.chronicler is None:  # старые циклы журнала: факты тогда писал ответчик
                parts += [_card(a) for a in c.changes if a.kind in FACT_KINDS]
            if failed:
                parts.append(_box("не выполнено", Text("\n".join(a.text for a in failed), style=ERR), ERR, ERR))
            parts += _rejected(c.actions)
            if not done and not failed and not c.responder.error:
                parts.append(Text("промолчал", style=DIM))

    if c.chronicler:
        parts.append(Text(""))
        parts.append(_agent_header("Агент-летописец", c.chronicler))
        if c.chronicler.error:
            parts.append(_box("ошибка", Text(f"{c.chronicler.error}\nпамять не изменена", style=ERR), ERR, ERR))
        if not c.chronicler.running:
            done = [a for a in c.changes if a.kind in FACT_KINDS]
            failed = [a for a in c.changes if a.kind == "error"]
            parts += [_card(a) for a in done]
            if failed:
                parts.append(_box("не записано", Text("\n".join(a.text for a in failed), style=ERR), ERR, ERR))
            parts += _rejected(c.changes)
            if not done and not failed and not c.chronicler.error:
                parts.append(Text("ничего нового", style=DIM))

    return Group(*parts) if parts else Text("цикл только начался", style=DIM)


# ── приложение ──


def when_label(at: datetime, now: datetime | None = None) -> str:
    """Сегодня — «15:20:38», раньше — «8 окт 23:41»."""
    now = now or datetime.now(at.tzinfo)
    if local(at).date() == local(now).date():
        return f"{local(at):%H:%M:%S}"
    return f"{day_month(at)} {local(at):%H:%M}"


class ClickTable(DataTable):
    """Таблица, где одиночный щелчок по ячейке сразу её выбирает (как Enter), а не только подсвечивает."""

    def _on_click(self, event) -> None:
        # Textual вызывает и этот обработчик, и DataTable._on_click (после него). Базовый выбирает ячейку,
        # только если курсор уже на ней, поэтому заранее ставим курсор туда, куда щёлкнули
        meta = event.style.meta
        if meta.get("row", -1) >= 0 and meta.get("column", -1) >= 0 and not meta.get("out_of_bounds"):
            self.cursor_coordinate = Coordinate(meta["row"], meta["column"])


class EditScreen(ModalScreen):
    """Окно правки одного значения: поле с текущим значением, «Сохранить» (или Enter), «Удалить» (если можно),
    Esc — отмена. Возвращает ("save", новое значение), ("delete", None) или None."""

    BINDINGS = [Binding("escape", "cancel", "отмена", priority=True)]  # иначе Esc забирает поле ввода
    DEFAULT_CSS = f"""
    EditScreen {{ align: center middle; background: $background 60%; }}
    #edit-box {{ width: 56; height: auto; border: round {HEAD}; border-title-color: {HEAD}; background: #11171b;
                 padding: 1 2; }}
    #edit-box Input {{ width: 1fr; margin-bottom: 1; }}
    #edit-actions {{ height: 1; }}
    #edit-actions Button {{ margin-right: 2; }}
    #edit-delete {{ background: #3a2224; color: {ERR}; }}
    """

    def __init__(self, title: str, value: str, placeholder: str, deletable: bool = True):
        super().__init__()
        self.box_title = title
        self.value = value
        self.placeholder = placeholder
        self.deletable = deletable

    def compose(self) -> ComposeResult:
        box = Vertical(id="edit-box")
        box.border_title = self.box_title
        with box:
            yield Input(self.value, placeholder=self.placeholder, id="edit-value")
            with Horizontal(id="edit-actions"):
                yield Button("Сохранить", id="edit-save", variant="primary")
                if self.deletable:
                    yield Button("Удалить", id="edit-delete")

    def on_mount(self) -> None:
        self.query_one("#edit-value", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._save()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "edit-save":
            self._save()
        elif event.button.id == "edit-delete":
            self.dismiss(("delete", None))

    def _save(self) -> None:
        value = self.query_one("#edit-value", Input).value.strip()
        self.dismiss(("save", value) if value or not self.deletable else None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class CallsScreen(ModalScreen):
    """Промпты и ответы моделей выбранного цикла."""

    BINDINGS = [Binding("escape,enter,q", "dismiss", "закрыть")]
    DEFAULT_CSS = f"""
    CallsScreen {{ align: center middle; background: $background 60%; }}
    #calls {{ width: 92%; height: 90%; border: round {HEAD}; border-title-color: {HEAD};
              border-subtitle-color: {DIM}; background: #11171b; padding: 0 1; }}
    """

    def __init__(self, cycle: CycleView, calls: list[CallView]):
        super().__init__()
        self.cycle = cycle
        self.call_views = calls

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="calls") as box:
            box.border_title = f"Промпты и ответы · цикл {when_label(self.cycle.at)}"
            box.border_subtitle = "Esc закрыть"
            yield Static(self._calls_view())

    def _calls_view(self) -> RenderableType:
        if not self.call_views:
            return Text("промптов этого цикла нет: модель не вызывалась или подробный лог не найден", style=DIM)
        parts: list[RenderableType] = []
        for call in self.call_views:
            parts.append(Rule(Text(f" {STEP_NAMES.get(call.step, call.step)} · {call.model} ", style=f"bold {HEAD}"),
                              style=LINE, align="left"))
            parts.append(_box("system", Text(call.system, style=DIM)))
            parts.append(_box("prompt", Text(call.prompt, style=FG)))
            parts.append(_box("ответ модели", Text(call.raw, style=BOT)))
        return Group(*parts)


class PanelApp(App):
    """Панель. С bot=корутина запускает бота внутри и слушает его события; без bot показывает cycles как есть.
    store нужен, чтобы подгружать сообщения циклов из журнала; logs_dir — промпты из details/<номер>.json."""

    TITLE = "tg_agent"
    CSS = f"""
    Screen {{ background: #11171b; color: {FG}; }}
    TabbedContent {{ height: 1fr; }}
    Tabs {{ height: 1; }}
    Tabs Underline {{ display: none; }}
    Tab {{ color: {DIM}; padding: 0 1; }}
    Tab.-active, Tabs:focus Tab.-active {{ color: {FG}; text-style: bold; background: transparent; }}
    Tab:hover {{ color: {FG}; }}
    TabPane {{ padding: 0; }}
    #body {{ height: 1fr; }}
    #models-box, #admin-box {{ padding: 1 1 0 1; }}
    .block {{ height: auto; border: round {LINE}; border-title-color: {HEAD}; border-subtitle-color: {DIM};
              padding: 1 2; margin-bottom: 1; }}
    .admin-row {{ height: 1; margin: 1 0 0 0; }}
    .admin-row Input {{ width: 28; margin-right: 2; }}
    .admin-row Button {{ margin-right: 2; }}
    #names {{ height: auto; max-height: 14; width: 60; margin-bottom: 1; }}
    #admin-kv {{ height: auto; width: 60; }}
    #mem-body {{ height: 1fr; }}
    #mem-left {{ width: 1fr; border: round {LINE}; border-title-color: {HEAD}; border-subtitle-color: {DIM}; }}
    #mem-searchbar {{ height: 1; margin: 0 0 1 0; }}
    #mem-search {{ width: 1fr; margin-right: 1; }}
    #facts {{ height: 1fr; }}
    #prompt-body {{ height: 1fr; }}
    #prompt-list {{ width: 27; overflow-x: hidden; border: round {LINE}; border-title-color: {HEAD};
                    border-subtitle-color: {DIM}; }}
    #prompt-right {{ width: 1fr; }}
    .prompt-box {{ border: round {LINE}; border-title-color: {HEAD}; border-subtitle-color: {DIM}; padding: 0 1; }}
    #prompt-box-system {{ height: 2fr; }}
    #prompt-box-prompt {{ height: 1fr; }}
    .prompt-text {{ height: 1fr; border: none; padding: 0; background: #11171b; scrollbar-size-vertical: 1; }}
    .prompt-text:focus {{ border: none; }}
    .prompt-text .text-area--cursor-line {{ background: #161d21; }}
    #prompt-actions {{ height: 1; padding: 0 2; }}
    #prompt-actions Button {{ margin-right: 2; }}
    #prompt-status {{ width: 1fr; color: {DIM}; }}
    #prompt-list:focus, #prompt-list:focus-within, .prompt-box:focus-within {{ border: round {LINE}; }}
    .agent-row {{ height: 1; margin-bottom: 1; }}
    .agent-name {{ width: 24; color: {HEAD}; }}
    .agent-row Select {{ width: 28; height: 1; margin-right: 2; }}
    .agent-row SelectCurrent {{ border: none; height: 1; padding: 0 1; background: #1e2528; }}
    .agent-row Select:focus > SelectCurrent {{ background: #24343a; }}
    #settings-actions {{ height: 1; margin-top: 1; }}
    /* кнопки и поля ввода в одну строку, без рамок */
    Button {{ height: 1; min-width: 12; border: none; padding: 0 2; background: #1e2528; color: {FG}; text-style: bold; }}
    Button:hover {{ background: #24343a; }}
    Button:focus {{ background: #2a4048; text-style: bold; }}
    Button.-primary {{ background: #1f6fd1; color: #ffffff; }}
    Input {{ height: 1; border: none; padding: 0 1; background: #1e2528; }}
    Input:focus {{ border: none; background: #24343a; }}
    #left {{ width: 39; overflow-x: hidden; border: round {LINE}; border-title-color: {HEAD}; border-subtitle-color: {DIM}; }}
    #right {{ width: 1fr; border: round {LINE}; border-title-color: {HEAD}; border-subtitle-color: {DIM};
              padding: 0 1; scrollbar-size-vertical: 1; }}
    DataTable {{ background: #11171b; height: 1fr; scrollbar-size-vertical: 1; }}
    /* рамки при фокусе не подсвечиваются: где фокус, видно по курсору */
    DataTable:focus, VerticalScroll:focus, Select:focus > SelectCurrent {{ border: none; }}
    /* и не светлеют: Textual по умолчанию подкрашивает таблицу в фокусе и красит курсор в другой цвет */
    DataTable:focus, DataTable:focus > .datatable--header {{ background-tint: 0%; }}
    DataTable:focus > .datatable--cursor, DataTable:focus > .datatable--fixed-cursor {{ background: #1d2c31; }}
    DataTable > .datatable--hover {{ background: transparent; }}
    #left:focus, #left:focus-within, #right:focus, #right:focus-within {{ border: round {LINE}; }}
    DataTable > .datatable--header {{ background: #11171b; color: {DIM}; }}
    DataTable > .datatable--cursor {{ background: #1d2c31; text-style: bold; }}
    """
    BINDINGS = [
        Binding("q", "quit", "выход"),
        Binding("enter", "calls", "промпты", show=False),
        Binding("tab", "focus_next", "окно", show=False),
        Binding("1", "tab('log')", "лог", show=False),
        Binding("2", "tab('models')", "модели", show=False),
        Binding("3", "tab('admin')", "админ", show=False),
        Binding("4", "tab('memory')", "память", show=False),
        Binding("5", "tab('prompts')", "промпты", show=False),
        Binding("ctrl+s", "save_prompt", "сохранить промпт", show=False, priority=True),
    ]

    def __init__(
        self,
        cycles: list[CycleView],
        bot: Callable[[], Awaitable[None]] | None = None,
        store=None,
        logs_dir: Path | None = None,
        info: events.BotStarted | None = None,
        now_step: str = "",
        conversation: int | None = None,
        settings: Settings | None = None,
        env_dir: Path | None = None,
        world_memory=None,
    ):
        super().__init__()
        self.cycles = cycles  # от старых к новым
        self.feed = CycleFeed(self.cycles)
        self.feed.now_step = now_step
        self.store = store
        self.logs_dir = Path(logs_dir) if logs_dir else None
        self.info = info
        self.conversation = conversation  # сколько сообщений в текущем разговоре
        self.settings = settings  # те же настройки, что у бота: правка во вкладке применяется сразу
        self.env_dir = Path(env_dir) if env_dir else None  # куда сохранять (env/); None — только применить
        self.world_memory = world_memory  # память о мире для поиска во вкладке «Память» (тот же гибридный поиск, что у бота)
        self._pending_chat: int | None = None  # новый CHAT_ID из вкладки «Админ», ждёт перезапуска
        self._bot = bot
        self._unsubscribe: Callable[[], None] | None = None
        self._selected: CycleView | None = None
        self._follow = True  # курсор держится на самом свежем, пока его не увели руками
        self._agent: str | None = None  # чьи промпты открыты во вкладке «Промпты»
        self._drafts: dict[tuple[str, str], str] = {}  # несохранённые правки: (агент, вид) → текст
        self._blink = False

    def compose(self) -> ComposeResult:
        with TabbedContent(id="tabs", initial="log"):
            with TabPane("Лог", id="log"):
                with Horizontal(id="body"):
                    table = DataTable(id="left", cursor_type="row", zebra_stripes=False,
                                      cursor_foreground_priority="renderable")  # цвет итога и под курсором
                    table.border_title = "Циклы"
                    table.border_subtitle = f"[{GO}]ответил[/] · [{DIM}]молчал[/] · [{ERR}]ошибка[/] · [{RUN}]идёт[/]"
                    yield table
                    right = VerticalScroll(id="right")
                    right.can_focus = True
                    with right:
                        yield Static(id="detail")
            with TabPane("Модели", id="models"):
                yield from self._models_form()
            with TabPane("Админ", id="admin"):
                yield from self._admin_form()
            with TabPane("Память", id="memory"):
                with Horizontal(id="mem-body"):
                    left = Vertical(id="mem-left")
                    left.border_title = "Память о мире"
                    with left:
                        with Horizontal(id="mem-searchbar"):
                            yield Input(placeholder="фраза — поиск тем же поиском, что у бота; пусто — все факты",
                                        id="mem-search")
                            yield Button("Найти", id="mem-find")
                        facts = DataTable(id="facts", cursor_type="row")
                        facts.add_column("id", width=5)
                        facts.add_column(Text("близость", justify="right"), width=8)
                        facts.add_column("факт", width=80)
                        facts.add_column("обновлён", width=13)
                        yield facts
            with TabPane("Промпты", id="prompts"):
                with Horizontal(id="prompt-body"):
                    plist = DataTable(id="prompt-list", cursor_type="row", show_header=False)
                    plist.border_title = "Агенты"
                    plist.border_subtitle = f"[{RUN}]●[/] не сохранён"
                    yield plist
                    with Vertical(id="prompt-right"):
                        for kind in prompts.KINDS:  # два поля друг над другом: системный промпт и промпт
                            with Vertical(id=f"prompt-box-{kind}", classes="prompt-box"):
                                yield TextArea(id=f"prompt-{kind}", classes="prompt-text", soft_wrap=True,
                                               show_line_numbers=False)
                        with Horizontal(id="prompt-actions"):
                            yield Button("Сохранить", id="prompt-save", variant="primary")
                            yield Button("Отменить правки", id="prompt-revert")
                            yield Static(id="prompt-status")

    # вкладка «Модели»: модель и effort каждого агента

    @staticmethod
    def _block(title: str, subtitle: str = "", **kw) -> Vertical:
        """Блок с рамкой и заголовком, как «Циклы» на «Логе»."""
        block = Vertical(classes="block", **kw)
        block.border_title = title
        block.border_subtitle = subtitle
        return block

    def _models_form(self) -> ComposeResult:
        with VerticalScroll(id="models-box"), self._block("Модели агентов"):
            if self.settings is None:
                yield Static("настройки доступны, когда бот запущен", classes="agent-name")
                return
            for agent in AGENTS:
                model = getattr(self.settings, f"{agent}_model")
                effort = getattr(self.settings, f"{agent}_effort") or DEFAULT_EFFORT
                models = MODELS if model in MODELS else (*MODELS, model)
                with Horizontal(classes="agent-row"):
                    yield Label(STEP_NAMES[agent], classes="agent-name")
                    yield Select([(m, m) for m in models], value=model, allow_blank=False, id=f"{agent}-model")
                    yield Select([(e, e) for e in (DEFAULT_EFFORT, *EFFORTS)], value=effort, allow_blank=False,
                                 id=f"{agent}-effort")
            with Horizontal(id="settings-actions"):
                yield Button("Сохранить", id="save", variant="primary")

    # вкладка «Админ»: бот, админ, имена участников

    def _admin_form(self) -> ComposeResult:
        with VerticalScroll(id="admin-box"):
            with self._block("Бот"):
                # чат и админ: щелчок или Enter по строке — правка
                yield ClickTable(id="admin-kv", cursor_type="row", show_header=False)
            with self._block("Имена в чате", "ник → имя, как /name"):
                if self.store is None:
                    yield Static("доступно, когда бот запущен", classes="agent-name")
                    return
                names = ClickTable(id="names", cursor_type="cell")  # щелчок или Enter по нику или имени — правка
                names.add_columns("ник", "имя")
                yield names
                with Horizontal(classes="admin-row"):
                    yield Input(placeholder="@ник", id="name-tag")
                    yield Input(placeholder="имя", id="name-value")
                    yield Button("Задать", id="set-name")

    def refresh_names(self) -> None:
        if self.store is None:
            return
        table = self.query_one("#names", DataTable)
        table.clear()
        for tag, name in self.store.names():
            table.add_row(f"@{tag}", name, key=tag)

    def edit_admin_row(self, key: str) -> None:
        """Щелчок или Enter по строке «чат» или «админ» — окно правки."""
        if self.settings is None:
            return
        if key == "chat":
            value = str(self._pending_chat or self.settings.chat_id or "")
            screen = EditScreen("Чат (id, применится после перезапуска бота)", value, "-100…", deletable=False)
        else:
            screen = EditScreen("Админ: Telegram id, только ему можно /name", str(self.settings.admin_id or ""),
                                "пусто — никому", deletable=False)
        self.push_screen(screen, lambda result: self._admin_edited(key, result))

    def _admin_edited(self, key: str, result) -> None:
        if result is None:
            return
        raw = result[1]
        if raw and not raw.lstrip("-").isdigit():
            self.notify("id — это число", severity="error")
            return
        if key == "chat":
            if not raw:
                return
            # чат меняется только после перезапуска: бот пишет в чат, который запомнил при старте
            self._pending_chat = int(raw) if int(raw) != self.settings.chat_id else None
            if self.env_dir is not None:
                write_env(self.env_dir / TELEGRAM_ENV, {"CHAT_ID": raw})
            self.notify(f"чат {raw}: применится после перезапуска бота", title="Чат")
        else:
            self.settings.admin_id = int(raw or 0)  # бот читает его при каждой команде /name
            if self.env_dir is not None:
                write_env(self.env_dir / TELEGRAM_ENV, {"ADMIN_ID": raw})
            self.notify(f"админ: {raw or 'никто'}", title="Админ")
        self.refresh_info()

    def set_name(self) -> None:
        tag = self.query_one("#name-tag", Input).value.strip().lstrip("@")
        name = self.query_one("#name-value", Input).value.strip()
        if not tag or not name or len(name) > 40:
            self.notify("нужны ник и имя (до 40 символов)", severity="error")
            return
        n = self.store.set_name(tag, name)
        self.query_one("#name-tag", Input).value = ""
        self.query_one("#name-value", Input).value = ""
        self.refresh_names()
        self.notify(f"@{tag.lower()} теперь {name}" + (f", переименовано {n} сообщ." if n else ""), title="Имена")

    def delete_name(self, tag: str) -> None:
        if self.store.delete_name(tag):
            self.refresh_names()
            self.notify(f"имя для @{tag} убрано", title="Имена")

    def on_data_table_cell_selected(self, event: DataTable.CellSelected) -> None:
        """Щелчок или Enter по нику или имени в таблице имён — окно правки."""
        if event.data_table.id != "names":
            return
        tag = event.cell_key.row_key.value
        name = dict(self.store.names()).get(tag, "")
        if event.coordinate.column == 0:
            screen = EditScreen(f"Ник для «{name}»", f"@{tag}", "@ник")
        else:
            screen = EditScreen(f"Имя для @{tag}", name, "имя")
        self.push_screen(screen, lambda result: self._edited(tag, name, event.coordinate.column, result))

    def _edited(self, tag: str, name: str, column: int, result) -> None:
        if result is None:
            return
        action, value = result
        if action == "delete":
            self.delete_name(tag)
            return
        if column == 0:  # новый ник: имя переезжает на него
            new_tag = value.lstrip("@").lower()
            if not new_tag or new_tag == tag:
                return
            self.store.delete_name(tag)
            n = self.store.set_name(new_tag, name)
            self.notify(f"@{tag} → @{new_tag}" + (f", переименовано {n} сообщ." if n else ""), title="Имена")
        else:
            if len(value) > 40 or value == name:
                return
            n = self.store.set_name(tag, value)
            self.notify(f"@{tag} теперь {value}" + (f", переименовано {n} сообщ." if n else ""), title="Имена")
        self.refresh_names()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        actions = {"save": self.save_settings,
                   "set-name": self.set_name, "mem-find": self.refresh_memory,
                   "prompt-save": self.action_save_prompt, "prompt-revert": self.revert_prompt}
        if event.button.id in actions:
            actions[event.button.id]()

    def save_settings(self) -> None:
        """Значения из формы — в настройки бота (модели и effort читаются на каждом вызове) и в .env."""
        s = self.settings
        changed = []
        for agent in AGENTS:
            model = self.query_one(f"#{agent}-model", Select).value
            effort = self.query_one(f"#{agent}-effort", Select).value
            effort = "" if effort == DEFAULT_EFFORT else effort
            if (model, effort) != (getattr(s, f"{agent}_model"), getattr(s, f"{agent}_effort")):
                changed.append(STEP_NAMES[agent])
            setattr(s, f"{agent}_model", model)
            setattr(s, f"{agent}_effort", effort)
        if self.info is not None:
            self.info.models = {a: getattr(s, f"{a}_model") for a in AGENTS}
        self.refresh_info()
        if self.env_dir is not None:
            try:
                s.save_env(self.env_dir / MODELS_ENV)
            except OSError as e:
                self.notify(f"не удалось записать {self.env_dir / MODELS_ENV}: {e}", severity="error")
                return
        self.notify(("изменено: " + ", ".join(changed)) if changed else "ничего не изменилось", title="Настройки")

    def action_tab(self, tab: str) -> None:
        """Переключает вкладку. Фокус переносится внутрь неё: TabbedContent возвращает вкладку,
        в которой остался фокус."""
        tabs = self.query_one(TabbedContent)
        tabs.active = tab
        # курсор — в таблицы, не в поля ввода: иначе следующая цифра вкладки напечатается в поле
        target = {"log": "#left", "models": "#models-box Select", "admin": "#admin-kv", "memory": "#facts",
                  "prompts": "#prompt-list"}[tab]
        widgets = self.query(target)
        (widgets.first() if widgets else tabs.query_one(f"#{tab}")).focus()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_column("время", key="time", width=17)  # забирает всю ширину: длительность и цена у правого края
        table.add_column(Text("длилось", justify="right"), key="dur", width=7)
        table.add_column(Text("$", justify="right"), key="cost", width=6)
        self.refresh_info()
        self.refresh_names()
        self.refresh_list()
        self.refresh_prompts()
        table.focus()
        self.set_interval(0.6, self._tick)
        if self._bot is not None:
            self._unsubscribe = events.subscribe(self.on_bot_event)
            self.run_worker(self._run_bot(), exit_on_error=False)

    def on_unmount(self) -> None:
        if self._unsubscribe:
            self._unsubscribe()

    async def _run_bot(self) -> None:
        try:
            await self._bot()
        except Exception as e:
            log.exception("бот упал")
            self.notify(f"{type(e).__name__}: {e}", title="Бот остановился", severity="error", timeout=600)

    # события живого бота
    # вкладка «Промпты»: системный промпт и промпт каждого агента; правка пишется в файл
    # и действует со следующего цикла

    def _editor(self, kind: str) -> TextArea:
        return self.query_one(f"#prompt-{kind}", TextArea)

    def refresh_prompts(self) -> None:
        """Список агентов; точка у тех, где есть несохранённая правка. Строки создаются один раз, дальше
        меняется только отметка: пересборка таблицы двигала бы курсор и переоткрывала промпты."""
        table = self.query_one("#prompt-list", DataTable)
        if not table.row_count:
            table.add_column("", width=1, key="mark")
            table.add_column("агент", width=20, key="agent")
            for agent in prompts.AGENTS:
                table.add_row(Text(" "), Text(STEP_NAMES[agent], style=FG), key=agent)
        for agent in prompts.AGENTS:
            dirty = any(a == agent for a, _ in self._drafts)
            table.update_cell(agent, "mark", Text("●", style=RUN) if dirty else Text(" "))

    def _keep_drafts(self) -> None:
        """Запоминает тексты из редакторов как несохранённые правки, если они отличаются от файлов."""
        if self._agent is None:
            return
        for kind in prompts.KINDS:
            text = self._editor(kind).text
            if text.strip("\n") == prompts.text(self._agent, kind):
                self._drafts.pop((self._agent, kind), None)
            else:
                self._drafts[self._agent, kind] = text

    def open_prompts(self, agent: str) -> None:
        """Открывает промпты агента: несохранённую правку, если она есть, иначе текст из файла."""
        if agent == self._agent:
            return
        self._keep_drafts()
        self._agent = None  # пока тексты подменяются, их изменение не считается правкой
        for kind in prompts.KINDS:
            self._editor(kind).load_text(self._drafts.get((agent, kind), prompts.text(agent, kind)))
        self._agent = agent
        self._prompt_frames()
        self.refresh_prompts()

    def _prompt_frames(self, error: str = "") -> None:
        """Заголовки двух полей с подстановками и строка состояния под ними."""
        for kind, label in prompts.KINDS.items():
            box = self.query_one(f"#prompt-box-{kind}", Vertical)
            box.border_title = f"{STEP_NAMES[self._agent]} · {label}"
            fields = prompts.FIELDS[self._agent, kind]
            box.border_subtitle = ("подстановки: " + " ".join("{" + f + "}" for f in fields)) if fields else "без подстановок"
        changed = any(a == self._agent for a, _ in self._drafts)
        status = Text(error, style=ERR) if error else Text("изменён, не сохранён · Ctrl+S" if changed else "", style=RUN)
        self.query_one("#prompt-status", Static).update(status)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if "prompt-text" in event.text_area.classes and self._agent is not None:
            had = set(self._drafts)
            self._keep_drafts()
            self._prompt_frames()
            if set(self._drafts) != had:
                self.refresh_prompts()

    def action_save_prompt(self) -> None:
        """Сохраняет оба промпта открытого агента в файлы. Если хоть один не проходит проверку
        (потеряна или лишняя подстановка), не сохраняется ни один."""
        if self._agent is None or self.query_one(TabbedContent).active != "prompts":
            return
        agent = self._agent
        texts = {kind: self._editor(kind).text for kind in prompts.KINDS}
        for kind, label in prompts.KINDS.items():
            if error := prompts.check(agent, kind, texts[kind]):
                self._prompt_frames(error=f"не сохранён · {label}: {error}")
                self.notify(f"{label}: {error}", title="Промпты не сохранены", severity="error")
                return
        try:
            for kind in prompts.KINDS:
                prompts.save(agent, kind, texts[kind])
        except OSError as e:
            self._prompt_frames(error=f"не сохранён: {e}")
            self.notify(str(e), title="Промпты не сохранены", severity="error")
            return
        for kind in prompts.KINDS:
            self._drafts.pop((agent, kind), None)
        self._prompt_frames()
        self.refresh_prompts()
        self.notify("действует со следующего цикла", title=f"Сохранено: {STEP_NAMES[agent]}")

    def revert_prompt(self) -> None:
        """Отбрасывает несохранённые правки открытого агента: в полях снова тексты из файлов."""
        if self._agent is None:
            return
        agent, self._agent = self._agent, None
        for kind in prompts.KINDS:
            self._drafts.pop((agent, kind), None)
            self._editor(kind).load_text(prompts.text(agent, kind))
        self._agent = agent
        self._prompt_frames()
        self.refresh_prompts()

    # вкладка «Память»: факты, поиск, память о чате

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        if event.pane.id == "memory":
            self.refresh_memory()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "mem-search":  # Enter в строке поиска = «Найти»
            self.refresh_memory()

    def refresh_memory(self) -> None:
        """Факты по фразе из строки поиска: гибридный поиск, как у бота, с близостью по эмбеддингам;
        пустая строка — все факты, свежие сверху. Считается в фоне: эмбеддинг фразы не мгновенный."""
        if self.store is None:
            return
        query = self.query_one("#mem-search", Input).value.strip()
        self.run_worker(self._load_facts(query), group="memory", exclusive=True)

    async def _load_facts(self, query: str) -> None:
        if query and self.world_memory is not None:
            found = await asyncio.to_thread(self.world_memory.search_scored, query, 30)
        else:
            facts = sorted((f for f, _ in await asyncio.to_thread(self.store.all_facts)),
                           key=lambda f: f.updated_at, reverse=True)
            if query:  # без модели эмбеддингов — простой поиск по подстроке
                facts = [f for f in facts if query.lower() in f.text.lower()]
            found = [(f, None) for f in facts]
        table = self.query_one("#facts", DataTable)
        table.clear()
        for f, score in found:
            table.add_row(f.id, Text("" if score is None else f"{score:.2f}", style=DIM, justify="right"),
                          f.text, when_label(f.updated_at))
        total = len(self.store.all_facts())
        self.query_one("#mem-left").border_subtitle = (
            f"«{query}»: {len(found)} из {total}" if query else f"{total} {plural(total, 'факт', 'факта', 'фактов')}")

    def on_bot_event(self, e: events.Event) -> None:
        if isinstance(e, events.BotStarted):
            self.info = e
            self.refresh_info()
            return
        if isinstance(e, events.ChatMessage):
            if self.conversation is not None:
                self.conversation += 1
            return
        c = self.feed.apply(e)
        if isinstance(e, events.ContextReady):
            self.conversation = len(e.messages)
        if isinstance(e, events.CycleStarted):
            self.refresh_list()
            return
        if isinstance(e, events.CycleFinished) and c is not None:
            self._update_row(c)
            if self.query_one(TabbedContent).active == "memory":  # летописец мог что-то поменять
                self.refresh_memory()
        if c is not None and c is self._selected:
            self.show_selected()

    # лента: свежие сверху
    def _ordered(self) -> list[CycleView]:
        return list(reversed(self.cycles))

    @staticmethod
    def _key(c: CycleView) -> str:
        return str(id(c))

    def _row(self, c: CycleView) -> tuple[Text, Text, Text]:
        color = STATUS_COLOR.get(c.status, DIM)
        blink = c.status == "running" and self._blink
        if c.cost_usd is None:
            cost = "…"
        else:
            cost = f"{c.cost_usd:.4f}"[1:] if c.cost_usd < 1 else f"{c.cost_usd:.2f}"  # «.0070»: колонка узкая
        dur = "…" if c.duration_s is None else f"{c.duration_s:.1f} с" if c.duration_s < 60 else f"{c.duration_s / 60:.0f} мин"
        return (
            Text(when_label(c.at), style=DIM if blink else color),
            Text(dur, style=color, justify="right"),
            Text(cost, style=color, justify="right"),
        )

    def _update_row(self, c: CycleView) -> None:
        table = self.query_one(DataTable)
        try:
            for key, cell in zip(("time", "dur", "cost"), self._row(c)):
                table.update_cell(self._key(c), key, cell)
        except Exception:
            self.refresh_list()

    def refresh_list(self) -> None:
        table = self.query_one(DataTable)
        ordered = self._ordered()
        table.clear()
        for c in ordered:
            table.add_row(*self._row(c), key=self._key(c))
        if ordered:
            keep = self._selected if (self._selected in ordered and not self._follow) else ordered[0]
            table.move_cursor(row=ordered.index(keep), animate=False)
            self._selected = keep
        self.show_selected()

    def selected(self) -> CycleView | None:
        return self._selected

    def _resolve(self, c: CycleView) -> None:
        """Цикл из журнала: сообщения и цели действий подгружаются из базы, когда цикл открыли."""
        if self.store is None:
            return
        if not c.messages and c.message_ids:
            c.messages = [m for i in c.message_ids if (m := self.store.get_message(i))]
        for a in c.actions + c.seen:
            if a.target is None and a.target_id:
                a.target = self.store.get_message(a.target_id)

    def show_selected(self) -> None:
        c = self.selected()
        right = self.query_one("#right", VerticalScroll)
        detail = self.query_one("#detail", Static)
        if c is None:
            right.border_title = "Цикл"
            detail.update(Text("циклов пока не было", style=DIM))
            return
        self._resolve(c)
        if c.status == "running":
            right.border_title = f"Цикл {when_label(c.at)} · {c.trigger} · идёт…"
        else:
            right.border_title = f"Цикл {when_label(c.at)} · {c.trigger} · {c.duration_s or 0:.1f} с · ${c.cost_usd or 0:.4f}"
        detail.update(render_cycle(c))

    def refresh_info(self) -> None:
        """«Админ»: строки «чат» и «админ»."""
        table = self.query_one("#admin-kv", DataTable)
        if not table.columns:
            table.add_column("", width=8)
            table.add_column("")
        table.clear()
        chat = self.settings.chat_id if self.settings else (self.info.chat_id if self.info else None)
        chat_text = Text(str(chat) if chat else "—", style=FG)
        if self._pending_chat is not None:
            chat_text.append(f"  → {self._pending_chat} после перезапуска", style=RUN)
        table.add_row(Text("чат", style=DIM), chat_text, key="chat")
        if self.settings is not None:
            admin = self.settings.admin_id
            table.add_row(Text("админ", style=DIM), Text(str(admin) if admin else "никто", style=FG), key="admin")

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "prompt-list":
            self.open_prompts(prompts.AGENTS[event.cursor_row])
            return
        ordered = self._ordered()
        if not 0 <= event.cursor_row < len(ordered):
            return
        changed = ordered[event.cursor_row] is not self._selected
        self._selected = ordered[event.cursor_row]
        self._follow = event.cursor_row == 0
        if changed:
            self.show_selected()
            self.query_one("#right", VerticalScroll).scroll_home(animate=False)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "left":  # Enter в ленте циклов; в таблице фактов — ничего
            self.action_calls()
        elif event.data_table.id == "admin-kv":
            self.edit_admin_row(event.row_key.value)
        elif event.data_table.id == "prompt-list":  # Enter в списке агентов — курсор в системный промпт
            self.query_one("#prompt-system", TextArea).focus()

    def action_calls(self) -> None:
        c = self.selected()
        if c is not None:
            self.push_screen(CallsScreen(c, c.calls or self._load_calls(c)))

    def _load_calls(self, c: CycleView) -> list[CallView]:
        """Промпты цикла из подробного лога details/<номер>.json."""
        if self.logs_dir is None or c.n is None:
            return []
        path = self.logs_dir / "details" / f"{c.n}.json"
        try:
            steps = json.loads(path.read_text(encoding="utf-8")).get("steps", [])
        except (OSError, ValueError):
            return []
        return [CallView(s.get("step", ""), s.get("model", ""), s.get("system", ""), s.get("prompt", ""),
                         s.get("raw") or s.get("error") or "") for s in steps]

    def _tick(self) -> None:
        running = [c for c in self.cycles if c.status == "running"]
        if not running:
            return
        self._blink = not self._blink
        table = self.query_one(DataTable)
        for c in running:
            try:
                table.update_cell(self._key(c), "time", self._row(c)[0])
            except Exception:
                pass


class PanelLogHandler(logging.Handler):
    """Предупреждения и служебные сообщения бота — всплывающими уведомлениями в панели.
    Блоки циклов и строки входящих сообщений сюда не идут: их показывает сама панель."""

    SKIP = ("tgbot.cycles", "tgbot.events")

    def __init__(self, app: App):
        super().__init__(level=logging.INFO)
        self.app = app

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith(self.SKIP):
            return
        text = record.getMessage()
        if text.startswith("←"):
            return
        severity = "error" if record.levelno >= logging.ERROR else "warning" if record.levelno >= logging.WARNING else "information"
        timeout = 30 if severity != "information" else 6
        try:
            if threading.current_thread() is threading.main_thread():
                self.app.notify(text, severity=severity, timeout=timeout)
            else:
                self.app.call_from_thread(self.app.notify, text, severity=severity, timeout=timeout)
        except Exception:
            pass  # панель уже закрывается
