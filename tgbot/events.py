"""Шина событий для живой панели (tgbot/panel.py): что происходит в цикле, пока он идёт.

Оркестратор шлёт события по ходу цикла, панель собирает из них сводку. Без подписчиков emit ничего
не делает. Ошибка подписчика пишется в лог и не мешает боту. Все события шлются из asyncio-цикла бота,
подписчик вызывается синхронно.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from collections.abc import Callable

from tgbot.models import Fact, LLMCall, Message, Trigger

log = logging.getLogger("tgbot.events")


@dataclass
class BotStarted:
    """Бот подключился к Telegram: кто он, какой чат слушает, какие модели у агентов."""

    name: str
    username: str
    chat_id: int
    models: dict[str, str]  # агент → модель
    memory_max_messages: int  # порог агента памяти о чате по числу сообщений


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
    """Агент начал работу. step: vision, chat_memory, filter, associations, chronicler, responder."""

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
    """Агент памяти о чате сократил разговор: повод (порог) и что сделано словами."""

    n: int
    reason: str
    description: str
    cut: int = 0  # сколько сообщений ушло из текущего разговора в память
    left: int = 0  # сколько осталось в разговоре
    words: int = 0  # длина памяти о чате после переписывания


@dataclass
class PhotoSeen:
    """Шаг «зрение» разобрался с фото из сообщения: описание, которое встало в его текст, или ошибка."""

    n: int
    message: Message  # как было до описания
    description: str | None = None
    error: str | None = None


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
    """Запросы агента-ассоциаций и найденные по ним факты. tree: запрос → факты, которые он нашёл
    первым (факт, найденный раньше другим запросом, повторно не попадает)."""

    n: int
    queries: list[str]
    facts: list[Fact]
    tree: list[tuple[str, list[Fact]]] = field(default_factory=list)


@dataclass
class BotAction:
    """Действие ответчика в чате. kind: answer, message, react — сделано; skipped — код отклонил вызов модели;
    error — не отправилось."""

    n: int
    kind: str
    text: str
    target: Message | None = None  # сообщение, на которое ответил или поставил реакцию


@dataclass
class FactChanged:
    """Изменение памяти о мире от летописца. kind: add, update, delete — сделано; skipped — код отклонил
    изменение модели; error — не записалось."""

    n: int
    kind: str
    text: str
    old: str | None = None  # прежний текст факта для update


@dataclass
class CycleFinished:
    n: int
    duration_s: float
    tokens: int
    cost_usd: float
    answered: bool  # бот что-то сделал в чате
    calls: list[LLMCall] = field(default_factory=list)


Event = (
    BotStarted | ChatMessage | CycleStarted | StepStarted | StepDone | PhotoSeen | MemoryShifted | ContextReady
    | FilterDecided | FactsFound | BotAction | FactChanged | CycleFinished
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
