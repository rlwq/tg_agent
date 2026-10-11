"""Журнал циклов: сводка каждого цикла (CycleView) из событий бота и её запись в data/logs/cycles.jsonl.

CycleFeed собирает сводку из событий (tgbot/events.py), CycleJournal пишет законченные циклы по строке JSON
и читает последние обратно. Пишется ботом в любом режиме, читает панель (tgbot/panel.py): так лента
непрерывная и переживает перезапуск. Сообщения хранятся по id (сами они в базе), промпты — в details/<номер>.json.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from tgbot import events
from tgbot.cyclelog import fmt_duration
from tgbot.models import Message, Trigger, TriggerKind

log = logging.getLogger("tgbot")

# "queries" — прежнее имя шага агента ассоциаций, оно осталось в старых логах
STEP_NAMES = {"vision": "зрение", "chat_memory": "агент памяти о чате", "memory": "агент памяти о чате", "filter": "агент-фильтр", "associations": "агент-ассоциаций", "queries": "агент-ассоциаций",
              "responder": "агент-ответчик", "chronicler": "агент-летописец"}
AGENT_FIELDS = {"vision": "vision", "chat_memory": "memory", "memory": "memory", "filter": "filter", "associations": "associations", "queries": "associations",
                "responder": "responder",
                "chronicler": "chronicler"}


@dataclass
class AgentRun:
    model: str
    duration_s: float = 0.0
    cost_usd: float = 0.0
    error: str | None = None
    running: bool = False


@dataclass
class ActionView:
    """Действие ответчика (kind как в events.BotAction) или изменение летописца (kind как в events.FactChanged)."""

    kind: str
    text: str
    target: Message | None = None
    old: str | None = None  # прежний текст факта для update
    target_id: str | None = None  # для журнала: сообщение подгружается из базы


@dataclass
class CallView:
    """Вызов модели для окна промптов."""

    step: str
    model: str
    system: str
    prompt: str
    raw: str


@dataclass
class CycleView:
    at: datetime
    trigger: str  # коротко, для ленты: «пауза 17 с», «15 подряд», «после тишины 40 мин»
    n: int | None = None
    status: str = "running"  # ok, silent, error, running
    duration_s: float | None = None
    cost_usd: float | None = None
    tokens: int = 0
    messages: list[Message] = field(default_factory=list)
    new_ids: set[str] = field(default_factory=set)
    summary: str = ""
    vision: AgentRun | None = None
    seen: list[ActionView] = field(default_factory=list)  # фото: kind seen (text — описание) или error
    memory: AgentRun | None = None
    memory_reason: str = ""
    memory_cut: int = 0
    memory_left: int = 0
    memory_words: int = 0
    filter: AgentRun | None = None
    passed: bool | None = None
    associations: AgentRun | None = None
    tree: list[tuple[str, list[str]]] = field(default_factory=list)  # запрос → найденные им факты
    responder: AgentRun | None = None
    actions: list[ActionView] = field(default_factory=list)
    chronicler: AgentRun | None = None
    changes: list[ActionView] = field(default_factory=list)  # что летописец сделал с памятью о мире
    calls: list[CallView] = field(default_factory=list)
    message_ids: list[str] = field(default_factory=list)  # из журнала, пока сообщения не подгружены


# ── сводки из событий ──


def trigger_label(t: Trigger) -> str:
    """Коротко для ленты: «пауза 17 с», «15 подряд», «после тишины 40 мин»."""
    if t.kind == TriggerKind.BURST_PAUSE:
        return f"пауза {fmt_duration(t.pause_s)}" if t.pause_s is not None else "пауза"
    if t.kind == TriggerKind.BURST_N:
        return f"{t.chain_len} подряд"
    if t.kind == TriggerKind.AFTER_SILENCE:
        return f"после тишины {fmt_duration(t.pause_s)}" if t.pause_s is not None else "первое сообщение"
    return str(t.kind)


class CycleFeed:
    """Собирает CycleView из событий бота. apply возвращает изменённый цикл."""

    def __init__(self, cycles: list[CycleView] | None = None):
        self.cycles = cycles if cycles is not None else []
        self.by_n: dict[int, CycleView] = {}
        self.now_step = ""  # что бот делает прямо сейчас

    def apply(self, e: events.Event) -> CycleView | None:
        if isinstance(e, events.CycleStarted):
            c = CycleView(at=e.trigger.at, trigger=trigger_label(e.trigger), n=e.n)
            self.cycles.append(c)
            self.by_n[e.n] = c
            return c
        c = self.by_n.get(getattr(e, "n", -1))
        if c is None:
            return None
        if isinstance(e, events.StepStarted):
            setattr(c, AGENT_FIELDS[e.step], AgentRun(e.model, running=True))
            self.now_step = STEP_NAMES.get(e.step, e.step)  # модель видна в заголовке агента
        elif isinstance(e, events.StepDone):
            model = e.calls[-1].model if e.calls else getattr(c, AGENT_FIELDS[e.step]).model
            setattr(c, AGENT_FIELDS[e.step], AgentRun(
                model, sum(x.duration_s for x in e.calls), sum(x.cost_usd or 0 for x in e.calls), e.error,
            ))
            c.calls += [CallView(e.step, x.model, x.system, x.prompt, x.raw or (x.error or "")) for x in e.calls]
            self.now_step = ""
        elif isinstance(e, events.PhotoSeen):
            c.seen.append(ActionView("seen" if e.description else "error", e.description or e.error or "",
                                     e.message, target_id=e.message.id))
        elif isinstance(e, events.MemoryShifted):
            c.memory_reason, c.memory_cut, c.memory_left, c.memory_words = e.reason, e.cut, e.left, e.words
        elif isinstance(e, events.ContextReady):
            c.messages, c.new_ids, c.summary = list(e.messages), set(e.new_ids), e.summary
            c.message_ids = [m.id for m in e.messages]
        elif isinstance(e, events.FilterDecided):
            c.passed = e.passed
        elif isinstance(e, events.FactsFound):
            c.tree = [(q, [f.text for f in fs]) for q, fs in e.tree] or [("", [f.text for f in e.facts])]
        elif isinstance(e, events.BotAction):
            c.actions.append(ActionView(e.kind, e.text, e.target, target_id=e.target.id if e.target else None))
        elif isinstance(e, events.FactChanged):
            c.changes.append(ActionView(e.kind, e.text, old=e.old))
        elif isinstance(e, events.CycleFinished):
            c.cost_usd, c.tokens, c.duration_s = e.cost_usd, e.tokens, e.duration_s
            agents = [c.vision, c.memory, c.filter, c.associations, c.responder, c.chronicler]
            failed = any(a and a.error for a in agents) or any(a.kind == "error" for a in c.actions + c.changes)
            c.status = "error" if failed else "ok" if e.answered else "silent"
            self.now_step = ""
            self.by_n.pop(e.n, None)
        return c


# ── журнал циклов ──


def _run_to_dict(r: AgentRun | None) -> dict | None:
    return None if r is None else {"model": r.model, "duration_s": round(r.duration_s, 3),
                                   "cost_usd": round(r.cost_usd, 6), "error": r.error}


def _run_from_dict(d: dict | None) -> AgentRun | None:
    return None if not d else AgentRun(d["model"], d.get("duration_s", 0.0), d.get("cost_usd", 0.0), d.get("error"))


def cycle_to_dict(c: CycleView) -> dict:
    return {
        "n": c.n, "at": c.at.isoformat(), "trigger": c.trigger, "status": c.status,
        "duration_s": None if c.duration_s is None else round(c.duration_s, 3),
        "cost_usd": None if c.cost_usd is None else round(c.cost_usd, 6), "tokens": c.tokens,
        "message_ids": c.message_ids or [m.id for m in c.messages], "new_ids": sorted(c.new_ids), "summary": c.summary,
        "vision": _run_to_dict(c.vision),
        "seen": [{"kind": a.kind, "text": a.text, "target_id": a.target_id} for a in c.seen],
        "memory": _run_to_dict(c.memory), "memory_reason": c.memory_reason, "memory_cut": c.memory_cut,
        "memory_left": c.memory_left, "memory_words": c.memory_words,
        "filter": _run_to_dict(c.filter), "passed": c.passed,
        "associations": _run_to_dict(c.associations), "tree": [[q, fs] for q, fs in c.tree],
        "responder": _run_to_dict(c.responder),
        "actions": [{"kind": a.kind, "text": a.text, "target_id": a.target_id} for a in c.actions],
        "chronicler": _run_to_dict(c.chronicler),
        "changes": [{"kind": a.kind, "text": a.text, "old": a.old} for a in c.changes],
    }


# до летописца факты писал ответчик: такие действия старых строк журнала показываются как изменения памяти
_OLD_FACT_KINDS = {"remember": "add", "update": "update", "delete": "delete"}


def cycle_from_dict(d: dict) -> CycleView:
    actions = [a for a in d.get("actions", []) if a["kind"] not in _OLD_FACT_KINDS]
    changes = [{**a, "kind": _OLD_FACT_KINDS[a["kind"]]} for a in d.get("actions", []) if a["kind"] in _OLD_FACT_KINDS]
    return CycleView(
        at=datetime.fromisoformat(d["at"]), trigger=d["trigger"], n=d.get("n"), status=d.get("status", "silent"),
        duration_s=d.get("duration_s"), cost_usd=d.get("cost_usd"), tokens=d.get("tokens", 0),
        message_ids=list(d.get("message_ids", [])), new_ids=set(d.get("new_ids", [])), summary=d.get("summary", ""),
        vision=_run_from_dict(d.get("vision")),
        seen=[ActionView(a["kind"], a["text"], target_id=a.get("target_id")) for a in d.get("seen", [])],
        memory=_run_from_dict(d.get("memory")), memory_reason=d.get("memory_reason", ""),
        memory_cut=d.get("memory_cut", 0), memory_left=d.get("memory_left", 0), memory_words=d.get("memory_words", 0),
        filter=_run_from_dict(d.get("filter")), passed=d.get("passed"),
        associations=_run_from_dict(d.get("associations") or d.get("queries")), tree=[(q, list(fs)) for q, fs in d.get("tree", [])],
        responder=_run_from_dict(d.get("responder")),
        actions=[ActionView(a["kind"], a["text"], target_id=a.get("target_id")) for a in actions],
        chronicler=_run_from_dict(d.get("chronicler")),
        changes=[ActionView(a["kind"], a["text"], old=a.get("old")) for a in changes + d.get("changes", [])],
    )


def _tail_lines(path: Path, n: int) -> list[str]:
    """Последние n строк файла, не читая его целиком."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = pos = f.tell()
        chunk, data = 64 * 1024, b""
        while pos > 0 and data.count(b"\n") <= n:
            pos = max(0, pos - chunk)
            f.seek(pos)
            data = f.read(end - pos)
    return data.decode("utf-8", errors="replace").splitlines()[-n:]


class CycleJournal:
    """Журнал циклов: одна строка JSON на законченный цикл в data/logs/cycles.jsonl.
    Пишется ботом в любом режиме (с панелью и --plain), панель читает его при запуске."""

    FILE = "cycles.jsonl"

    def __init__(self, logs_dir: Path):
        self.path = Path(logs_dir) / self.FILE
        self.feed = CycleFeed()

    def on_event(self, e: events.Event) -> None:
        c = self.feed.apply(e)
        if isinstance(e, events.CycleFinished) and c is not None:
            self.feed.cycles.remove(c)  # в памяти держим только идущие циклы
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(cycle_to_dict(c), ensure_ascii=False) + "\n")
            except OSError as err:
                log.warning("не удалось записать журнал циклов %s: %s", self.path, err)

    @classmethod
    def load(cls, logs_dir: Path, limit: int = 2000) -> list[CycleView]:
        """Последние limit циклов, от старых к новым. Битые строки пропускаются."""
        path = Path(logs_dir) / cls.FILE
        if not path.exists():
            return []
        cycles = []
        for line in _tail_lines(path, limit):
            try:
                cycles.append(cycle_from_dict(json.loads(line)))
            except (ValueError, KeyError, TypeError):
                continue
        return cycles
