"""Кратковременная память: закреплённое (pinned_id) и сводка тем. Набор текущих сообщений считается из журнала."""

from __future__ import annotations

from dataclasses import asdict

from tgbot.config import Settings
from tgbot.models import MemoryResult, Message, Topic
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


def _duration(seconds: float) -> str:
    """«2 ч 15 мин», «45 мин», «3 ч»."""
    minutes = int(seconds // 60)
    h, m = divmod(minutes, 60)
    if h and m:
        return f"{h} ч {m} мин"
    if h:
        return f"{h} ч"
    return f"{m} мин"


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
    def summary(self) -> list[Topic]:
        return [Topic(**t) for t in self.store.get_state("summary", [])]

    def current_messages(self) -> list[Message]:
        return self.store.messages_from(self.pinned_id)

    def safety_reason(self) -> str | None:
        """Причина запустить агента-память в обход фильтра (словами для лога) или None."""
        s = self.settings
        msgs = self.current_messages()
        if len(msgs) > s.safety_max_messages:
            return f"в текущем разговоре {_messages_word(len(msgs))}"
        tokens = estimate_tokens(msgs)
        if tokens > s.safety_max_tokens:
            return f"текущий разговор ≈{_tokens(tokens)} токенов"
        last = self.store.last_messages(2)
        if len(last) == 2:
            pause = (last[1].ts - last[0].ts).total_seconds()
            if pause >= s.safety_long_pause_s:
                return f"пауза {_duration(pause)} перед последним сообщением"
        return None

    def apply(self, result: MemoryResult, chain_start_id: str | None) -> str:
        """Проверяет и сохраняет результат агента-памяти. Возвращает описание для читаемого лога."""
        store = self.store
        old_id = self.pinned_id
        old_summary = self.summary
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
            note = f" (id {result.new_pinned_id} не найден, закреплённое прежнее)"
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
        store.set_state("summary", [asdict(t) for t in result.summary])

        shift = (new_pos - old_pos) if new_pos is not None and old_pos is not None else 0
        parts = [f"закреплённое сдвинуто на {_messages_word(shift)}" if shift > 0 else "закреплённое не сдвинуто"]
        old_titles = {t.title for t in old_summary}
        new_titles = [t.title for t in result.summary if t.title not in old_titles]
        if new_titles:
            word = "новая тема" if len(new_titles) == 1 else "новые темы"
            shown = ", ".join(f"«{t}»" for t in new_titles[:2])
            more = f", +{len(new_titles) - 2}" if len(new_titles) > 2 else ""
            parts.append(f"{word} {shown}{more}")
        else:
            parts.append("сводка обновлена")
        return " · ".join(parts) + note
