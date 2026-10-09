"""TUI-панель бота (Textual): слева сработавшие триггеры, справа сводка по выбранному циклу.

Панель только показывает данные. Каждый цикл описан CycleView; откуда они берутся (живой бот или
выдуманные данные в tgbot/panel_mock.py), панели не важно.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static

from tgbot import events
from tgbot.agents.common import local
from tgbot.cyclelog import fmt_duration
from tgbot.memory.short_term import plural
from tgbot.models import Message, Trigger, TriggerKind

# цвета макета
FG, DIM, HEAD, LINE = "#d6dfdc", "#6f8580", "#8fb3ad", "#2a3a40"
GO, ERR, RUN, ASK, BOT = "#6fd39a", "#f07a6e", "#e2b35c", "#7cc3e8", "#c9a2f0"

STATUS_COLOR = {"ok": GO, "silent": ERR, "error": ERR, "running": RUN}
log = logging.getLogger("tgbot")

STEP_NAMES = {"memory": "агент-память", "filter": "фильтр", "queries": "агент-долгая-память", "responder": "ответчик"}


@dataclass
class AgentRun:
    model: str
    duration_s: float = 0.0
    cost_usd: float = 0.0
    error: str | None = None
    running: bool = False


@dataclass
class ActionView:
    """Действие ответчика. kind: answer, message, react, remember, skipped, error."""

    kind: str
    text: str
    target: Message | None = None


@dataclass
class CallView:
    """Вызов модели для окна «подробнее»."""

    step: str
    model: str
    system: str
    prompt: str
    raw: str


@dataclass
class CycleView:
    at: datetime
    trigger: str  # коротко, для списка: «пауза 17 с», «15 подряд», «после тишины 40 мин»
    status: str = "running"  # ok, silent, error, running
    cost_usd: float | None = None
    tokens: int = 0
    messages: list[Message] = field(default_factory=list)
    new_ids: set[str] = field(default_factory=set)
    summary: str = ""
    memory: AgentRun | None = None
    memory_reason: str = ""
    memory_description: str = ""
    filter: AgentRun | None = None
    passed: bool | None = None
    queries_agent: AgentRun | None = None
    queries: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    responder: AgentRun | None = None
    actions: list[ActionView] = field(default_factory=list)
    calls: list[CallView] = field(default_factory=list)


@dataclass
class SessionView:
    started: datetime
    now_step: str = ""  # что бот делает прямо сейчас, пусто — ждёт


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


def _box(title: str, body: RenderableType) -> Panel:
    return Panel(body, title=Text(f" {title} ", style=HEAD), title_align="left",
                 border_style=LINE, padding=(0, 1))


def _two(left: Panel, right: Panel) -> Table:
    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(ratio=1)
    t.add_column(ratio=1)
    t.add_row(left, right)
    return t


def _bullets(items: list[str], style: str) -> Text:
    if not items:
        return Text("—", style=DIM)
    out = Text()
    for i, item in enumerate(items):
        if i:
            out.append("\n")
        out.append("• ", style=DIM).append(item, style=style)
    return out


def _messages(c: CycleView) -> RenderableType:
    """Сетка «время | текст»: перенос длинного сообщения идёт под текстом. Новые отмечены полоской."""
    if not c.messages:
        return Text("(сообщений нет)", style=DIM)
    by_id = {m.id: m for m in c.messages}
    grid = Table.grid(padding=(0, 1))
    grid.add_column(no_wrap=True)
    grid.add_column(ratio=1)
    for m in c.messages:
        new = m.id in c.new_ids
        when = Text("▍" if new else " ", style=RUN).append(f"{local(m.ts):%H:%M}", style=DIM)
        body = Text("Бот" if m.is_bot else m.author, style=BOT if m.is_bot else (FG if new else DIM))
        reply = by_id.get(m.reply_to) if m.reply_to else None
        if reply:
            body.append(f" → {'Бот' if reply.is_bot else reply.author}", style=DIM)
        body.append(": ", style=DIM).append(m.text, style=FG if new else DIM)
        grid.add_row(when, body)
    return grid


def _actions(actions: list[ActionView]) -> Text:
    if not actions:
        return Text("• промолчал", style=DIM)
    out = Text()
    for i, a in enumerate(actions):
        if i:
            out.append("\n")
        out.append("• ", style=DIM)
        who = ("Бот" if a.target and a.target.is_bot else a.target.author) if a.target else ""
        quoted = f"«{a.target.text[:40]}{'…' if len(a.target.text) > 40 else ''}»" if a.target else ""
        if a.kind == "answer":
            out.append("ответил ", style=f"bold {BOT}").append(f"{who} на {quoted}\n", style=FG)
            out.append(f"    «{a.text}»", style=BOT)
        elif a.kind == "message":
            out.append("написал ", style=f"bold {BOT}").append(f"«{a.text}»", style=BOT)
        elif a.kind == "react":
            out.append("реакция ", style=f"bold {BOT}").append(f"{a.text} на {who} {quoted}", style=FG)
        elif a.kind == "remember":
            out.append("запомнил ", style=f"bold {BOT}").append(a.text, style=FG)
        elif a.kind == "skipped":
            out.append("пропущено ", style=f"bold {ERR}").append(a.text, style=ERR)
        else:
            out.append("ошибка ", style=f"bold {ERR}").append(a.text, style=ERR)
    return out


def render_cycle(c: CycleView) -> RenderableType:
    parts: list[RenderableType] = []

    if c.memory:
        parts.append(_agent_header("Агент-память", c.memory))
        if c.memory.error:
            parts.append(Text(f"ошибка: {c.memory.error}", style=ERR))
        elif not c.memory.running:
            parts.append(Text(f"повод: {c.memory_reason}\n{c.memory_description}", style=RUN))
        parts.append(Text(""))

    if c.filter:
        parts.append(_agent_header("Агент-фильтр", c.filter))
        words = len(c.summary.split())
        parts.append(_two(
            _box(f"Сообщения в контексте · {len(c.messages)}", _messages(c)),
            _box(f"Память о чате · {words} {plural(words, 'слово', 'слова', 'слов')}",
                 Text(c.summary or "(пусто)", style=FG)),
        ))
        if c.filter.error:
            parts.append(Rule(Text(" ОШИБКА ", style=f"bold {ERR}"), style=ERR, characters="╌"))
            parts.append(Text(c.filter.error, style=ERR))
        elif c.passed is True:
            parts.append(Rule(Text(" ОДОБРЕНО ", style=f"bold {GO}"), style=GO, characters="╌"))
        elif c.passed is False:
            parts.append(Rule(Text(" ОТКАЗАНО ", style=f"bold {ERR}"), style=ERR, characters="╌"))

    if c.queries_agent:
        parts.append(Text(""))
        parts.append(_agent_header("Агент-долгая-память", c.queries_agent))
        if not c.queries_agent.running:
            parts.append(_two(
                _box(f"Запросы бота · {len(c.queries)}", _bullets(c.queries, FG)),
                _box(f"Найдено в памяти · {len(c.facts)}", _bullets(c.facts, ASK)),
            ))

    if c.responder:
        parts.append(Text(""))
        parts.append(_agent_header("Агент-ответчик", c.responder))
        if c.responder.error:
            parts.append(Text(f"ошибка: {c.responder.error}", style=ERR))
        elif not c.responder.running:
            parts.append(_actions(c.actions))

    return Group(*parts) if parts else Text("цикл только начался", style=DIM)


# ── живой бот: сводки из событий ──


def trigger_label(t: Trigger) -> str:
    """Коротко для списка: «пауза 17 с», «15 подряд», «после тишины 40 мин»."""
    if t.kind == TriggerKind.BURST_PAUSE:
        return f"пауза {fmt_duration(t.pause_s)}" if t.pause_s is not None else "пауза"
    if t.kind == TriggerKind.BURST_N:
        return f"{t.chain_len} подряд"
    if t.kind == TriggerKind.AFTER_SILENCE:
        return f"после тишины {fmt_duration(t.pause_s)}" if t.pause_s is not None else "первое сообщение"
    return str(t.kind)


class CycleFeed:
    """Собирает CycleView из событий бота (tgbot/events.py). apply возвращает изменённый цикл."""

    def __init__(self, cycles: list[CycleView] | None = None):
        self.cycles = cycles if cycles is not None else []
        self.by_n: dict[int, CycleView] = {}
        self.now_step = ""  # что бот делает прямо сейчас

    def apply(self, e: events.Event) -> CycleView | None:
        if isinstance(e, events.CycleStarted):
            c = CycleView(at=e.trigger.at, trigger=trigger_label(e.trigger))
            self.cycles.append(c)
            self.by_n[e.n] = c
            return c
        c = self.by_n.get(getattr(e, "n", -1))
        if c is None:
            return None
        if isinstance(e, events.StepStarted):
            setattr(c, _AGENT_FIELD[e.step], AgentRun(e.model, running=True))
            self.now_step = f"{STEP_NAMES.get(e.step, e.step)} · {e.model}"
        elif isinstance(e, events.StepDone):
            model = e.calls[-1].model if e.calls else getattr(c, _AGENT_FIELD[e.step]).model
            setattr(c, _AGENT_FIELD[e.step], AgentRun(
                model, sum(x.duration_s for x in e.calls), sum(x.cost_usd or 0 for x in e.calls), e.error,
            ))
            c.calls += [CallView(e.step, x.model, x.system, x.prompt, x.raw or (x.error or "")) for x in e.calls]
            self.now_step = ""
        elif isinstance(e, events.MemoryShifted):
            c.memory_reason, c.memory_description = e.reason, e.description
        elif isinstance(e, events.ContextReady):
            c.messages, c.new_ids, c.summary = list(e.messages), set(e.new_ids), e.summary
        elif isinstance(e, events.FilterDecided):
            c.passed = e.passed
        elif isinstance(e, events.FactsFound):
            c.queries, c.facts = list(e.queries), [f.text for f in e.facts]
        elif isinstance(e, events.BotAction):
            c.actions.append(ActionView(e.kind, e.text, e.target))
        elif isinstance(e, events.CycleFinished):
            c.cost_usd, c.tokens = e.cost_usd, e.tokens
            agents = [c.memory, c.filter, c.queries_agent, c.responder]
            failed = any(a and a.error for a in agents) or any(a.kind == "error" for a in c.actions)
            c.status = "ok" if e.answered else ("error" if failed else "silent")
            self.now_step = ""
        return c


_AGENT_FIELD = {"memory": "memory", "filter": "filter", "queries": "queries_agent", "responder": "responder"}


# ── приложение ──


class CallsScreen(ModalScreen):
    """Промпты и ответы моделей выбранного цикла."""

    BINDINGS = [Binding("escape,enter,q", "dismiss", "закрыть")]
    DEFAULT_CSS = f"""
    CallsScreen {{ align: center middle; background: $background 60%; }}
    #calls {{ width: 90%; height: 90%; border: round {HEAD}; background: #11171b; padding: 0 1; }}
    """

    def __init__(self, cycle: CycleView):
        super().__init__()
        self.cycle = cycle

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="calls") as box:
            box.border_title = f"Промпты и ответы · цикл {local(self.cycle.at):%H:%M:%S}"
            box.border_subtitle = "Esc закрыть"
            yield Static(self._calls_view())

    def _calls_view(self) -> RenderableType:
        if not self.cycle.calls:
            return Text("в этом цикле модель не вызывалась", style=DIM)
        parts: list[RenderableType] = []
        for call in self.cycle.calls:
            parts.append(Rule(Text(f" {STEP_NAMES.get(call.step, call.step)} · {call.model} ", style=HEAD),
                              style=LINE, align="left"))
            parts.append(_box("system", Text(call.system, style=DIM)))
            parts.append(_box("prompt", Text(call.prompt, style=FG)))
            parts.append(_box("ответ модели", Text(call.raw, style=BOT)))
        return Group(*parts)


class PanelApp(App):
    """Панель. С bot=корутина запускает бота внутри и слушает его события; без bot показывает cycles как есть."""

    TITLE = "tg_agent"
    CSS = f"""
    Screen {{ background: #11171b; color: {FG}; }}
    #body {{ height: 1fr; }}
    #left {{ width: 48; overflow-x: hidden; border: round {LINE}; border-title-color: {HEAD}; border-subtitle-color: {DIM}; }}
    #right {{ width: 1fr; border: round {LINE}; border-title-color: {HEAD}; border-subtitle-color: {DIM};
              padding: 0 1; scrollbar-size-vertical: 1; }}
    #left:focus-within, #right:focus {{ border: round {HEAD}; }}
    DataTable {{ background: #11171b; height: 1fr; scrollbar-size-vertical: 1; }}
    DataTable > .datatable--header {{ background: #11171b; color: {DIM}; }}
    DataTable > .datatable--cursor {{ background: #1d2c31; text-style: bold; }}
    #bar {{ height: 1; background: #1a2428; }}
    #status {{ width: 1fr; color: {FG}; padding: 0 1; }}
    #keys {{ width: auto; color: {FG}; padding: 0 1; }}
    """
    BINDINGS = [
        Binding("q", "quit", "выход"),
        Binding("enter", "calls", "подробнее", show=False),
        Binding("tab", "focus_next", "окно", show=False),
    ]

    def __init__(
        self,
        cycles: list[CycleView],
        session: SessionView,
        bot: Callable[[], Awaitable[None]] | None = None,
    ):
        super().__init__()
        self.cycles = cycles  # от старых к новым
        self.session = session
        self.feed = CycleFeed(self.cycles)
        self._bot = bot
        self._unsubscribe: Callable[[], None] | None = None
        self._selected: CycleView | None = None
        self._follow = True  # курсор держится на самом свежем, пока его не увели руками
        self._blink = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="body"):
            table = DataTable(id="left", cursor_type="row", zebra_stripes=False,
                              cursor_foreground_priority="renderable")  # цвет итога и под курсором
            table.border_title = "Триггеры"
            table.border_subtitle = f"[{GO}]ответил[/] · [{ERR}]не ответил[/] · [{RUN}]идёт[/]"
            yield table
            right = VerticalScroll(id="right")
            right.can_focus = True
            with right:
                yield Static(id="detail")
        with Horizontal(id="bar"):
            yield Static(id="status")
            yield Static(f"[{DIM}]Tab[/] окно  [{DIM}]↑↓[/] листать  [{DIM}]Enter[/] промпты  [{DIM}]q[/] выход",
                         id="keys")

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_column("время", key="time", width=9)
        table.add_column("триггер", key="trigger", width=20)
        table.add_column(Text("$", justify="right"), key="cost", width=8)
        self.refresh_list()
        table.focus()
        self.set_interval(0.6, self._tick)
        self.set_interval(15, self.refresh_status)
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
    def on_bot_event(self, e: events.Event) -> None:
        c = self.feed.apply(e)
        self.session.now_step = self.feed.now_step
        if isinstance(e, (events.CycleStarted, events.CycleFinished)):
            self.refresh_list()
            return
        if c is not None and c is self.selected():
            self.show_selected()
        self.refresh_status()

    # список: свежие сверху
    def _ordered(self) -> list[CycleView]:
        return list(reversed(self.cycles))

    @staticmethod
    def _key(c: CycleView) -> str:
        return str(id(c))

    def _row(self, c: CycleView) -> tuple[Text, Text, Text]:
        color = STATUS_COLOR[c.status]
        blink = c.status == "running" and self._blink
        cost = "…" if c.cost_usd is None else f"{c.cost_usd:.4f}"
        return (
            Text(f"{local(c.at):%H:%M:%S}", style=DIM if blink else color),
            Text(c.trigger, style=color),
            Text(cost, style=color, justify="right"),
        )

    def refresh_list(self) -> None:
        table = self.query_one(DataTable)
        ordered = self._ordered()
        table.clear()
        for c in ordered:
            table.add_row(*self._row(c), key=self._key(c))
        table.border_title = f"Триггеры · {len(self.cycles)}"
        if ordered:
            keep = self._selected if (self._selected in ordered and not self._follow) else ordered[0]
            table.move_cursor(row=ordered.index(keep), animate=False)
            self._selected = keep
        self.show_selected()
        self.refresh_status()

    def selected(self) -> CycleView | None:
        return self._selected

    def show_selected(self) -> None:
        c = self.selected()
        right = self.query_one("#right", VerticalScroll)
        detail = self.query_one("#detail", Static)
        if c is None:
            right.border_title = "Цикл"
            detail.update(Text("циклов пока не было", style=DIM))
            return
        right.border_title = f"Цикл {local(c.at):%H:%M:%S}"
        right.border_subtitle = "Enter — промпты и ответы моделей"
        detail.update(render_cycle(c))

    def refresh_status(self) -> None:
        done = [c for c in self.cycles if c.status != "running"]
        answered = sum(c.status == "ok" for c in done)
        tokens = sum(c.tokens for c in done)
        cost = sum(c.cost_usd or 0 for c in done)
        mins = int((datetime.now(self.session.started.tzinfo) - self.session.started).total_seconds() // 60)
        now = f"[{RUN}]{self.session.now_step}…[/]" if self.session.now_step else f"[{DIM}]ждёт сообщений[/]"
        tok = f"{tokens / 1000:.0f}k" if tokens >= 1000 else str(tokens)
        self.query_one("#status", Static).update(
            f"[{DIM}]сессия[/] {mins // 60}:{mins % 60:02d}  [{LINE}]│[/]  "
            f"[{DIM}]циклов[/] {len(self.cycles)} [{DIM}]· ответов[/] {answered}  [{LINE}]│[/]  "
            f"{tok} [{DIM}]токенов ·[/] ${cost:.3f}  [{LINE}]│[/]  [{DIM}]сейчас:[/] {now}"
        )

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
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
        self.action_calls()

    def action_calls(self) -> None:
        c = self.selected()
        if c is not None:
            self.push_screen(CallsScreen(c))

    def _tick(self) -> None:
        running = [c for c in self.cycles if c.status == "running"]
        if not running:
            return
        self._blink = not self._blink
        table = self.query_one(DataTable)
        for c in running:
            table.update_cell(self._key(c), "time", self._row(c)[0])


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
