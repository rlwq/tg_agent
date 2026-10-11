"""Логи цикла: короткий читаемый блок + подробный JSON (см. docs/spec.md, «Логи»)."""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from tgbot.agents.common import local
from tgbot.models import LLMCall, Message, Trigger, TriggerKind

NAME_WIDTH = 13  # ширина колонки имён шагов (с пробелом-разделителем)


def quote(text: str, n: int = 60) -> str:
    """Текст в «ёлочках», переносы → пробел, длинное обрезается до n символов с «…»."""
    t = " ".join((text or "").split())
    if len(t) > n:
        t = t[: n - 1].rstrip() + "…"
    return f"«{t}»"


def msg_ref(m: Message) -> str:
    """Сообщение словами: 'Вова «кто выиграет?»'."""
    return f"{m.author} {quote(m.text)}"


def fmt_duration(s: float) -> str:
    """17 с · 5 мин · 2 ч 10 мин."""
    s = int(round(s))
    if s < 60:
        return f"{s} с"
    if s < 3600:
        return f"{s // 60} мин"
    h, m = divmod(s // 60, 60)
    return f"{h} ч {m} мин" if m else f"{h} ч"


def fmt_tokens(n: int) -> str:
    """6800 → 6.8k, 950 → 950."""
    if n < 1000:
        return str(n)
    return f"{n / 1000:.1f}k"


def fmt_cost(usd: float) -> str:
    """0.0123 → $0.012, 0.00042 → $0.0004."""
    return f"${usd:.3f}" if usd >= 0.001 else f"${usd:.4f}"


def _plural_msgs(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} сообщение"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} сообщения"
    return f"{n} сообщений"


def describe_trigger(t: Trigger) -> str:
    """Триггер словами для заголовка блока."""
    if t.kind == TriggerKind.AFTER_SILENCE:
        if t.pause_s is None:
            return "первое сообщение после молчания"
        return f"первое сообщение после молчания ({fmt_duration(t.pause_s)})"
    if t.kind == TriggerKind.BURST_PAUSE:
        pause = f"{fmt_duration(t.pause_s)}, " if t.pause_s is not None else ""
        return f"пауза после цепочки ({pause}{_plural_msgs(t.chain_len)})"
    if t.kind == TriggerKind.BURST_N:
        return f"каждые {t.chain_len} сообщений в цепочке"
    return str(t.kind)


def _json_default(o: Any) -> Any:
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    if isinstance(o, datetime):
        return o.isoformat()
    if isinstance(o, Enum):
        return o.value
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


class CycleLog:
    """Копит строки и данные одного цикла; finish() пишет оба лога."""

    def __init__(self, n: int, trigger: Trigger, logs_dir: Path, logger: logging.Logger):
        self.n = n
        self.trigger = trigger
        self.logs_dir = Path(logs_dir)
        self.logger = logger
        self._t0 = time.monotonic()
        self._t1: float | None = None  # когда цикл остановил часы (freeze)
        self._lines: list[str] = []
        self._calls: list[LLMCall] = []
        self._data: dict[str, Any] = {}

    def header(self) -> str:
        hhmmss = local(self.trigger.at).strftime("%H:%M:%S")
        return f"── {hhmmss} · цикл #{self.n} · триггер: {describe_trigger(self.trigger)} ──"

    def step(self, name: str, first: str, *more: str, top: bool = False) -> None:
        """Строка шага: имя в колонке, текст; доп. строки с отступом под текстом. top — в начало блока."""
        lines = [f"{name:<{NAME_WIDTH - 1}} {first}", *(" " * NAME_WIDTH + line for line in more)]
        if top:
            self._lines[:0] = lines
        else:
            self._lines += lines

    def error(self, name: str, reason: str, top: bool = False) -> None:
        self.step(name, f"ОШИБКА · {reason}", top=top)

    def freeze(self) -> None:
        """Останавливает часы цикла: то, что доделывается в фоне, в его время не входит."""
        if self._t1 is None:
            self._t1 = time.monotonic()

    def calls(self, *calls: LLMCall) -> None:
        self._calls.extend(calls)

    def data(self, key: str, value: Any) -> None:
        self._data[key] = value

    @property
    def elapsed(self) -> float:
        return (self._t1 or time.monotonic()) - self._t0

    @property
    def all_calls(self) -> list[LLMCall]:
        return list(self._calls)

    @property
    def details_rel(self) -> str:
        return f"details/{self.n}.json"

    def finish(self, compact: bool = False) -> str:
        """Пишет блок в logger и readable.log, подробности в details/<n>.json. Возвращает блок.

        compact=True (цикл со skip): без строки «итого», время и стоимость дописываются в последнюю строку.
        """
        dur = self.elapsed
        tokens = sum(c.tokens for c in self._calls)
        cost = sum(c.cost_usd or 0 for c in self._calls)
        lines = [self.header(), *self._lines]
        if compact:
            if len(lines) > 1:
                lines[-1] += f" · {dur:.1f} с · {fmt_cost(cost)}"
            else:
                lines.append(f"{'итого':<{NAME_WIDTH - 1}} {dur:.1f} с · {fmt_cost(cost)}")
        else:
            lines.append(
                f"{'итого':<{NAME_WIDTH - 1}} {dur:.1f} с · {fmt_tokens(tokens)} токенов · {fmt_cost(cost)}"
                f" · подробно: {self.details_rel}"
            )
        block = "\n".join(lines)

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        details = {
            "cycle": self.n,
            "trigger": self.trigger,
            "trigger_text": describe_trigger(self.trigger),
            "duration_s": round(dur, 3),
            "tokens": tokens,
            "cost_usd": round(cost, 6),
            "readable": lines,
            "steps": [
                {
                    "step": c.step,
                    "model": c.model,
                    "duration_s": round(c.duration_s, 3),
                    "input_tokens": c.input_tokens,
                    "cache_read_tokens": c.cache_read_tokens,
                    "cache_write_tokens": c.cache_write_tokens,
                    "output_tokens": c.output_tokens,
                    "cost_usd": None if c.cost_usd is None else round(c.cost_usd, 6),
                    "attempts": c.attempts,
                    "error": c.error,
                    "system": c.system,
                    "prompt": c.prompt,
                    "raw": c.raw,
                    "parsed": c.parsed,
                }
                for c in self._calls
            ],
            "data": self._data,
        }
        try:
            path = self.logs_dir / self.details_rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(details, ensure_ascii=False, indent=2, default=_json_default),
                encoding="utf-8",
            )
        except OSError as e:
            self.logger.warning("не удалось записать %s: %s", self.details_rel, e)
        try:
            with open(self.logs_dir / "readable.log", "a", encoding="utf-8") as f:
                f.write(block + "\n\n")
        except OSError as e:
            self.logger.warning("не удалось записать readable.log: %s", e)
        self.logger.info(block)
        return block
