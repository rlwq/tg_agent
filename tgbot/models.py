"""Общие сущности. Все модули обмениваются только этими структурами (см. docs/spec.md, «Обзор»)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal


class TriggerKind(StrEnum):
    AFTER_SILENCE = "after_silence"
    BURST_PAUSE = "burst_pause"
    BURST_N = "burst_n"


@dataclass
class Trigger:
    """Событие от триггеров. `pause_s` и `chain_len` нужны только для читаемого лога."""

    kind: TriggerKind
    at: datetime
    # id первого сообщения свежей цепочки, вызвавшей триггер: агент памяти о чате не может закрепить позже него
    chain_start_id: str | None = None
    chain_len: int = 0
    pause_s: float | None = None


@dataclass
class Message:
    id: str  # id сообщения в Telegram, строкой
    author: str  # имя в чате
    text: str
    ts: datetime
    reply_to: str | None = None
    is_bot: bool = False
    author_tag: str | None = None  # ник автора в Telegram без @: по нему /name переименовывает его сообщения
    photo: str | None = None  # file_id фото в Telegram, пока шаг «зрение» его не описал; потом None
    forwarded_from: str | None = None  # от кого переслано (человек, чат или канал), если сообщение пересланное


@dataclass
class Fact:
    id: str
    text: str
    created_at: datetime
    updated_at: datetime


@dataclass
class FilterResult:
    decision: Literal["pass", "skip"]


@dataclass
class MemoryResult:
    new_pinned_id: str
    summary: str  # новый текст памяти о чате целиком


@dataclass
class LLMCall:
    """Один вызов модели: всё, что нужно подробному логу."""

    step: str
    model: str
    system: str
    prompt: str
    raw: str
    parsed: dict[str, Any] | None
    input_tokens: int = 0  # вход без кеша
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None  # None, если цены модели нет в таблице (llm.PRICES)
    duration_s: float = 0.0
    attempts: int = 1
    error: str | None = None

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens + self.output_tokens


class StepFailed(Exception):
    """Шаг не дал валидного результата (после повтора). Оркестратор решает, что делать."""

    def __init__(self, step: str, reason: str, calls: list[LLMCall] | None = None):
        super().__init__(f"{step}: {reason}")
        self.step = step
        self.reason = reason
        self.calls = calls or []
