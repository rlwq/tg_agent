"""Общее для агентов: форматирование сообщений и тем в текст промпта, мелкие помощники схем."""

from __future__ import annotations

from datetime import UTC

from tgbot.models import Message, Topic

# строка или null (для необязательных полей строгой схемы)
NULLABLE_STR = {"anyOf": [{"type": "string"}, {"type": "null"}]}

CHAT_STYLE = (
    "Ты участник чата друзей в Telegram, а не ассистент. Пишешь по-русски, коротко и естественно, "
    "как живой человек в переписке: без приветствий, списков и канцелярита."
)


def _hhmm(m: Message, with_date: bool) -> str:
    ts = m.ts.astimezone(UTC) if m.ts.tzinfo else m.ts
    return ts.strftime("%d.%m %H:%M" if with_date else "%H:%M")


def format_message(m: Message, with_date: bool = False) -> str:
    """`[123] 18:42 Вова → [120]: текст`; бот помечается «(бот)»."""
    author = f"{m.author} (бот)" if m.is_bot else m.author
    arrow = f" → [{m.reply_to}]" if m.reply_to else ""
    text = m.text.replace("\n", " ⏎ ")
    return f"[{m.id}] {_hhmm(m, with_date)} {author}{arrow}: {text}"


def format_messages(msgs: list[Message], new_ids: set[str] | None = None, with_date: bool = False) -> str:
    """Сообщения построчно. Если задан new_ids, новые помечаются «* » в начале строки."""
    if not msgs:
        return "(сообщений нет)"
    lines = []
    for m in msgs:
        line = format_message(m, with_date)
        if new_ids is not None:
            line = ("* " if m.id in new_ids else "  ") + line
        lines.append(line)
    return "\n".join(lines)


def format_topics(topics: list[Topic]) -> str:
    """Сводка списком тем."""
    if not topics:
        return "(сводка пуста)"
    lines = []
    for i, t in enumerate(topics, 1):
        lines.append(f"{i}. «{t.title}» ({t.from_ts} — {t.to_ts}): {t.who_said_what}")
    return "\n".join(lines)


def s(value) -> str:
    """Строка из значения модели (None → "", лишние пробелы срезаны)."""
    return value.strip() if isinstance(value, str) else ""
