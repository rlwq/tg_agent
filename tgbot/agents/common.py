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


def _author(m: Message) -> str:
    """Кто написал; у пересланного — ещё и от кого переслано."""
    name = "Бот" if m.is_bot else m.author
    return f"{name} (переслано от {m.forwarded_from})" if m.forwarded_from else name


def _text(m: Message) -> str:
    return m.text.replace(chr(10), " ⏎ ")


def _quote(m: Message, by_id: dict[str, Message], with_id: bool = False) -> str | None:
    """Строка над ответом, как в Discord: `| Тимур: начало исходного...`. Исходное ищется среди показанных
    сообщений; если его там нет — `| раннее сообщение`. None, если сообщение не ответ."""
    if not m.reply_to:
        return None
    orig = by_id.get(m.reply_to)
    tag = f"[{m.reply_to}] " if with_id else ""
    if orig is None:
        return f"| {tag}раннее сообщение"
    return f"| {tag}{'Бот' if orig.is_bot else orig.author}: {_short(orig.text, QUOTE_LEN)}"


QUOTE_LEN = 60  # сколько символов исходного сообщения показывать над ответом


def format_messages_plain(msgs: list[Message], context: list[Message] = ()) -> str:
    """Без id: `18:42 Вова: текст`. Над ответом — строка с исходным сообщением: `| Тимур: начало...`.
    Пересланное: `18:42 Вова (переслано от Игнат): текст`. Бот всегда подписан «Бот».
    Исходное сообщение ищется в msgs и context."""
    if not msgs:
        return "(сообщений нет)"
    by_id = {m.id: m for m in [*context, *msgs]}
    lines = []
    for m in msgs:
        if quote := _quote(m, by_id):
            lines.append(quote)
        lines.append(f"{_hhmm(m)} {_author(m)}: {_text(m)}")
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


def format_messages_by_day(msgs: list[Message], context: list[Message] = ()) -> str:
    """С id, день отдельной строкой при смене дня: `— 8 окт —`, затем `[123] 18:42 Вова: текст`.
    Над ответом — строка с исходным сообщением и его id: `| [120] Тимур: начало...`.
    Пересланное: `[123] 18:42 Вова (переслано от Игнат): текст`. Бот подписан «Бот»."""
    if not msgs:
        return "(сообщений нет)"
    by_id = {m.id: m for m in [*context, *msgs]}
    lines, day = [], None
    for m in msgs:
        d = day_month(m.ts)
        if d != day:
            lines.append(f"— {d} —")
            day = d
        if quote := _quote(m, by_id, with_id=True):
            lines.append(quote)
        lines.append(f"[{m.id}] {_hhmm(m)} {_author(m)}: {_text(m)}")
    return "\n".join(lines)


def s(value) -> str:
    """Строка из значения модели (None → "", лишние пробелы срезаны)."""
    return value.strip() if isinstance(value, str) else ""
