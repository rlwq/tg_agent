"""Шина событий для живой панели (tgbot/panel.py): что происходит в цикле, пока он идёт.

Оркестратор шлёт события по ходу цикла, панель собирает из них сводку. Без подписчиков emit ничего
не делает. Ошибка подписчика пишется в лог и не мешает боту. Все события шлются из asyncio-цикла бота,
подписчик вызывается синхронно.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

from tgbot.models import Fact, LLMCall, Message, Trigger

log = logging.getLogger("tgbot.events")


@dataclass
class ChatMessage:
    """Сообщение попало в журнал чата: от человека или отправленное ботом."""

    message: Message


@dataclass
class CycleStarted:
    n: int
    trigger: Trigger


@dataclass
class StepStarted:
    """Агент начал работу. step: memory, filter, queries, responder."""

    n: int
    step: str
    model: str


@dataclass
class StepDone:
    """Агент закончил: все попытки вызова модели и ошибка шага, если он провалился."""

    n: int
    step: str
    calls: list[LLMCall]
    error: str | None = None


@dataclass
class MemoryShifted:
    """Агент-память сократил разговор: повод (порог) и что сделано словами."""

    n: int
    reason: str
    description: str


@dataclass
class ContextReady:
    """Что увидел фильтр: текущий разговор, необработанные среди них и память о чате на этот момент."""

    n: int
    messages: list[Message]
    new_ids: set[str]
    summary: str


@dataclass
class FilterDecided:
    n: int
    passed: bool


@dataclass
class FactsFound:
    """Запросы агента-долгой-памяти и найденные по ним факты."""

    n: int
    queries: list[str]
    facts: list[Fact]


@dataclass
class BotAction:
    """Действие ответчика. kind: answer, message, react, remember, skipped, error."""

    n: int
    kind: str
    text: str
    target: Message | None = None  # сообщение, на которое ответил или поставил реакцию


@dataclass
class CycleFinished:
    n: int
    duration_s: float
    tokens: int
    cost_usd: float
    answered: bool  # бот что-то сделал в чате
    calls: list[LLMCall] = field(default_factory=list)


Event = (
    ChatMessage | CycleStarted | StepStarted | StepDone | MemoryShifted | ContextReady
    | FilterDecided | FactsFound | BotAction | CycleFinished
)

_subscribers: list[Callable[[Event], None]] = []


def subscribe(fn: Callable[[Event], None]) -> Callable[[], None]:
    """Подписывает fn на все события. Возвращает функцию отписки."""
    _subscribers.append(fn)

    def unsubscribe() -> None:
        if fn in _subscribers:
            _subscribers.remove(fn)

    return unsubscribe


def emit(event: Event) -> None:
    for fn in list(_subscribers):
        try:
            fn(event)
        except Exception:
            log.exception("подписчик событий упал на %s", type(event).__name__)
