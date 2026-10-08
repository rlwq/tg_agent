"""Общие сущности. Все модули обмениваются только этими структурами (см. docs/spec.md, «Обзор»)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal


class TriggerKind(StrEnum):
    PING = "ping"
    AFTER_SILENCE = "after_silence"
    BURST_PAUSE = "burst_pause"
    BURST_N = "burst_n"


@dataclass
class Trigger:
    """Событие от триггеров. `pause_s` и `chain_len` нужны только для читаемого лога."""

    kind: TriggerKind
    at: datetime
    # id первого сообщения свежей цепочки, вызвавшей триггер: агент-память не может закрепить позже него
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


@dataclass
class Topic:
    title: str
    who_said_what: str
    from_ts: str
    to_ts: str


@dataclass
class Fact:
    id: str
    text: str
    created_at: datetime
    updated_at: datetime


@dataclass
class FilterResult:
    decision: Literal["pass", "skip"]
    memory_flag: bool
    reason: str


@dataclass
class MemoryResult:
    new_pinned_id: str
    summary: list[Topic]


@dataclass
class SummaryResult:
    situation: str
    relevant_topics: list[str]
    relevant_facts: list[Fact]  # только из найденных, с исходными id
    key_messages: list[str]  # id сообщений


@dataclass
class RememberOp:
    op: Literal["add", "update", "delete"]
    id: str | None = None
    text: str | None = None


@dataclass
class ResponderResult:
    action: Literal["answer", "message", "react", "silent"]
    reply_to: str | None = None
    text: str | None = None
    emoji: str | None = None
    remember: list[RememberOp] = field(default_factory=list)


@dataclass
class LLMCall:
    """Один вызов модели: всё, что нужно подробному логу."""

    step: str
    model: str
    system: str
    prompt: str
    raw: str
    parsed: dict[str, Any] | None
    input_tokens: int = 0
    output_tokens: int = 0
    duration_s: float = 0.0
    attempts: int = 1
    error: str | None = None

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class StepFailed(Exception):
    """Шаг не дал валидного результата (после повтора). Оркестратор решает, что делать."""

    def __init__(self, step: str, reason: str, calls: list[LLMCall] | None = None):
        super().__init__(f"{step}: {reason}")
        self.step = step
        self.reason = reason
        self.calls = calls or []
