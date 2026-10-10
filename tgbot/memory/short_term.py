"""Кратковременная память: закреплённое (pinned_id) и память о чате (один текст).
Набор текущих сообщений считается из журнала."""

from __future__ import annotations


from tgbot.config import Settings
from tgbot.models import MemoryResult, Message
from tgbot.storage import Store


def plural(n: int, one: str, few: str, many: str) -> str:
    """Русское склонение: 1 сообщение, 2 сообщения, 5 сообщений."""
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _messages_word(n: int) -> str:
    return f"{n} {plural(n, 'сообщение', 'сообщения', 'сообщений')}"


def _tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def estimate_tokens(messages: list[Message]) -> int:
    """Грубая оценка: ≈ 4 символа на токен."""
    return sum(len(m.text) for m in messages) // 4


class ShortTermMemory:
    def __init__(self, store: Store, settings: Settings):
        self.store = store
        self.settings = settings

    @property
    def pinned_id(self) -> str | None:
        return self.store.get_state("pinned_id")

    @property
    def summary(self) -> str:
        """Память о чате: один текст, его целиком переписывает агент памяти о чате."""
        return self.store.get_state("summary", "")

    def current_messages(self) -> list[Message]:
        return self.store.messages_from(self.pinned_id)

    def memory_reason(self) -> str | None:
        """Почему пора запускать агента памяти о чате (словами для лога), или None, если порог не достигнут."""
        s = self.settings
        msgs = self.current_messages()
        if len(msgs) > s.memory_max_messages:
            return f"в текущем разговоре {_messages_word(len(msgs))}"
        tokens = estimate_tokens(msgs)
        if tokens > s.memory_max_tokens:
            return f"текущий разговор ≈{_tokens(tokens)} токенов"
        return None

    def apply(self, result: MemoryResult, chain_start_id: str | None) -> str:
        """Проверяет и сохраняет результат агента памяти о чате. Возвращает описание для читаемого лога."""
        store = self.store
        old_id = self.pinned_id
        # старое закреплённое: если не задано или пропало, считаем началом журнала
        old_pos = store.position(old_id) if old_id is not None else None
        if old_pos is None:
            first = store.messages_from(None)[:1]
            old_pos = store.position(first[0].id) if first else None

        new_id = result.new_pinned_id
        new_pos = store.position(new_id) if new_id else None
        note = ""
        if new_pos is None:
            new_id, new_pos = old_id, old_pos
            note = f" (id {result.new_pinned_id or '(пусто)'} не найден, закреплённое прежнее)"
        else:
            chain_pos = store.position(chain_start_id) if chain_start_id is not None else None
            if chain_pos is not None and new_pos > chain_pos:
                new_id, new_pos = chain_start_id, chain_pos
                note = " (прижато к началу свежей цепочки)"
            if old_pos is not None and new_pos < old_pos:
                new_id, new_pos = old_id, old_pos
                note = " (назад нельзя, закреплённое прежнее)"

        if new_id is not None:
            store.set_state("pinned_id", new_id)
        if result.summary:  # пустой ответ не стирает память
            store.set_state("summary", result.summary)

        shift = (new_pos - old_pos) if new_pos is not None and old_pos is not None else 0
        moved = f"закреплённое сдвинуто на {_messages_word(shift)}" if shift > 0 else "закреплённое не сдвинуто"
        words = len(self.summary.split())
        return f"{moved} · память {words} {plural(words, 'слово', 'слова', 'слов')}" + note
