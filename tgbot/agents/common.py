"""Общее для агентов: форматирование сообщений и времени в текст промпта."""

from __future__ import annotations

from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo

from tgbot.models import Message

_TZ: tzinfo = UTC  # часовой пояс чата для всех времён в промптах; задаётся set_timezone при запуске


def set_timezone(name: str) -> None:
    global _TZ
    _TZ = ZoneInfo(name)


def local(d: datetime) -> datetime:
    """Время в часовом поясе чата (время без пояса считается UTC)."""
    return (d if d.tzinfo else d.replace(tzinfo=UTC)).astimezone(_TZ)


def _hhmm(m: Message) -> str:
    return f"{local(m.ts):%H:%M}"


def _short(text: str, limit: int = 30) -> str:
    """Начало текста по словам, не длиннее limit символов, с «...», если обрезано."""
    text = text.replace("\n", " ")
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0] or text[:limit]
    return cut + "..."


def format_messages_plain(msgs: list[Message], context: list[Message] = ()) -> str:
    """Без id: `18:42 Вова: текст → Тимур: начало исходного...`. Бот всегда подписан «Бот».
    Исходное сообщение ищется в msgs и context; если его там нет, стрелка ведёт на «раннее сообщение»."""
    if not msgs:
        return "(сообщений нет)"
    by_id = {m.id: m for m in [*context, *msgs]}

    def author(m: Message) -> str:
        return "Бот" if m.is_bot else m.author

    lines = []
    for m in msgs:
        line = f"{_hhmm(m)} {author(m)}: {m.text.replace(chr(10), ' ⏎ ')}"
        if m.reply_to:
            orig = by_id.get(m.reply_to)
            line += f" → {author(orig)}: {_short(orig.text)}" if orig else " → раннее сообщение"
        lines.append(line)
    return "\n".join(lines)


MONTHS = ("янв", "фев", "мар", "апр", "мая", "июн", "июл", "авг", "сен", "окт", "ноя", "дек")


def day_month(d: datetime) -> str:
    """«8 окт»: месяц словом, чтобы дату не путали со временем."""
    d = local(d)
    return f"{d.day} {MONTHS[d.month - 1]}"


WEEKDAYS = ("пн", "вт", "ср", "чт", "пт", "сб", "вс")


def weekday(d: datetime) -> str:
    """«чт»: день недели, чтобы модель считала «в субботу», «завтра» без календаря."""
    return WEEKDAYS[local(d).weekday()]


def now_line(d: datetime) -> str:
    """«пт, 9 окт 15:25» для строки «Сейчас»."""
    return f"{weekday(d)}, {day_month(d)} {local(d):%H:%M}"


def format_messages_by_day(msgs: list[Message]) -> str:
    """С id, день отдельной строкой при смене дня: `— 8 окт —`, затем `[123] 18:42 Вова → [120]: текст`.
    Бот подписан «Бот»."""
    if not msgs:
        return "(сообщений нет)"
    lines, day = [], None
    for m in msgs:
        d = day_month(m.ts)
        if d != day:
            lines.append(f"— {d} —")
            day = d
        author = "Бот" if m.is_bot else m.author
        arrow = f" → [{m.reply_to}]" if m.reply_to else ""
        lines.append(f"[{m.id}] {_hhmm(m)} {author}{arrow}: {m.text.replace(chr(10), ' ⏎ ')}")
    return "\n".join(lines)


def s(value) -> str:
    """Строка из значения модели (None → "", лишние пробелы срезаны)."""
    return value.strip() if isinstance(value, str) else ""
