"""Триггеры: решают, когда запускать цикл (см. docs/spec.md, «Триггеры»). Без LLM."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Callable

from tgbot.config import Settings
from tgbot.models import Message, Trigger, TriggerKind


class TriggerEngine:
    """Следит за сообщениями чата и таймером паузы, вызывает fire(Trigger).

    Цепочка = сообщения людей с момента последнего срабатывания (любого).
    Сообщения бота игнорируются полностью: не входят в цепочку и не трогают таймеры.
    """

    def __init__(self, settings: Settings, fire: Callable[[Trigger], None]):
        self.settings = settings
        self.fire = fire
        self._chain: list[str] = []  # id сообщений текущей цепочки
        self._last_at: float | None = None  # loop.time() последнего сообщения человека
        self._timer: asyncio.TimerHandle | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def on_message(self, m: Message, is_ping: bool) -> None:
        """Вызывать из asyncio-цикла на каждое новое сообщение чата."""
        if m.is_bot:
            return
        self._loop = asyncio.get_running_loop()
        now = self._loop.time()
        silence = None if self._last_at is None else now - self._last_at
        self._last_at = now
        self._chain.append(m.id)
        self._cancel_timer()

        if is_ping:
            self._fire(TriggerKind.PING)
        elif silence is None or silence >= self.settings.silence_s:
            self._fire(TriggerKind.AFTER_SILENCE, pause_s=silence)
        elif len(self._chain) >= self.settings.burst_n:
            self._fire(TriggerKind.BURST_N)
        else:
            self._timer = self._loop.call_later(self.settings.burst_pause_s, self._on_pause)

    def close(self) -> None:
        self._cancel_timer()

    def _on_pause(self) -> None:
        self._timer = None
        if not self._chain:
            return
        pause = self._loop.time() - self._last_at if self._loop and self._last_at is not None else None
        self._fire(TriggerKind.BURST_PAUSE, pause_s=pause)

    def _fire(self, kind: TriggerKind, pause_s: float | None = None) -> None:
        t = Trigger(
            kind=kind,
            at=datetime.now(UTC),
            chain_start_id=self._chain[0] if self._chain else None,
            chain_len=len(self._chain),
            pause_s=pause_s,
        )
        # после любого срабатывания цепочка и таймер обнуляются
        self._chain = []
        self._cancel_timer()
        self.fire(t)

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
