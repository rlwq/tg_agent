"""Связка с Telegram (aiogram 3): приём сообщений одного чата и действия бота."""

from __future__ import annotations

from datetime import UTC

from aiogram import Bot
from aiogram.enums import ChatAction
from aiogram.types import Message as TgMessage
from aiogram.types import ReactionTypeEmoji, ReplyParameters

from .agents.vision import PHOTO
from .models import Message
from .storage import Store


def author_name(tg: TgMessage) -> str:
    if tg.from_user:
        return tg.from_user.full_name
    if tg.sender_chat:
        return tg.sender_chat.title or "канал"
    return "кто-то"


def message_text(tg: TgMessage) -> str:
    """Текст или подпись; для медиа без подписи короткая пометка, чтобы сообщение не потерялось.
    Фото помечается всегда, и с подписью: шаг «зрение» потом впишет в пометку описание."""
    if tg.photo:
        return f"{PHOTO} {tg.caption}" if tg.caption else PHOTO
    if tg.text or tg.caption:
        return tg.text or tg.caption
    for attr, label in (
        ("sticker", "[стикер]"), ("photo", "[фото]"), ("video", "[видео]"), ("voice", "[голосовое]"),
        ("video_note", "[кружок]"), ("animation", "[гифка]"), ("document", "[файл]"), ("poll", "[опрос]"),
    ):
        if getattr(tg, attr, None):
            if attr == "sticker" and tg.sticker.emoji:
                return f"[стикер {tg.sticker.emoji}]"
            return label
    return "[сообщение]"


def forwarded_from(tg: TgMessage, bot_id: int, names: dict[str, str] | None = None) -> str | None:
    """От кого переслано сообщение: имя человека (из /name по нику, если оно задано), название чата
    или канала. None — сообщение не пересланное."""
    origin = getattr(tg, "forward_origin", None)
    if origin is None:
        return None
    user = getattr(origin, "sender_user", None)
    if user is not None:
        if user.id == bot_id:
            return "Бот"
        return (names or {}).get((user.username or "").lower()) or user.full_name
    chat = getattr(origin, "sender_chat", None) or getattr(origin, "chat", None)
    return getattr(origin, "sender_user_name", None) or (chat.title if chat else None) or "кто-то"


def to_message(tg: TgMessage, bot_id: int, author: str | None = None, names: dict[str, str] | None = None) -> Message:
    """author — как показывать автора агентам (имя из /name); по умолчанию подпись в Telegram.
    names — имена из /name по никам: так же подписывается тот, от кого сообщение переслано."""
    return Message(
        id=str(tg.message_id),
        author=author or author_name(tg),
        text=message_text(tg),
        ts=tg.date.astimezone(UTC),
        reply_to=str(tg.reply_to_message.message_id) if tg.reply_to_message else None,
        is_bot=bool(tg.from_user and tg.from_user.id == bot_id),
        author_tag=((tg.from_user.username or "").lower() or None) if tg.from_user else None,
        photo=tg.photo[-1].file_id if tg.photo else None,  # самый крупный размер
        forwarded_from=forwarded_from(tg, bot_id, names),
    )


NAME_USAGE = ("/name @ник Имя — как бот будет звать участника\n"
              "/name Имя — себя, или того, на чьё сообщение отвечаешь\n"
              "/name — список имён")


def name_command(store: Store, tg: TgMessage, args: str | None, admin_id: int) -> str:
    """Команда /name: имя участника вместо подписи в Telegram, по нику. Только для админа (ADMIN_ID в .env).
    Возвращает ответ бота."""
    sender = tg.from_user.id if tg.from_user else None
    if not admin_id:
        return f"команда выключена: впиши в .env ADMIN_ID={sender or '<твой id>'} и перезапусти бота"
    if sender != admin_id:
        return "имена задаёт только админ"
    args = (args or "").strip()
    if not args:
        rows = store.names()
        return "\n".join(f"@{tag} — {name}" for tag, name in rows) if rows else "имён пока нет\n\n" + NAME_USAGE
    first, _, rest = args.partition(" ")
    if first.startswith("@"):
        tag, name = first, rest.strip()
    else:  # себе или автору сообщения, на которое отвечают
        target = tg.reply_to_message.from_user if tg.reply_to_message and tg.reply_to_message.from_user else tg.from_user
        if not target or not target.username:
            return "у него нет ника в Telegram, задать имя не получится"
        tag, name = "@" + target.username, args
    if not name or len(name) > 40:
        return NAME_USAGE
    n = store.set_name(tag, name)
    return f"ок, {tag} теперь {name}" + (f" (переименовал {n} сообщ. в истории)" if n else "")


class TelegramChat:
    """Реализация ChatPort для оркестратора."""

    def __init__(self, bot: Bot, chat_id: int, bot_id: int, bot_name: str):
        self.bot = bot
        self.chat_id = chat_id
        self.bot_id = bot_id
        self.bot_name = bot_name

    async def answer(self, reply_to: str, text: str) -> Message:
        sent = await self.bot.send_message(
            self.chat_id, text,
            reply_parameters=ReplyParameters(message_id=int(reply_to), allow_sending_without_reply=True),
        )
        return to_message(sent, self.bot_id)

    async def message(self, text: str) -> Message:
        sent = await self.bot.send_message(self.chat_id, text)
        return to_message(sent, self.bot_id)

    async def react(self, msg_id: str, emoji: str) -> None:
        await self.bot.set_message_reaction(
            self.chat_id, int(msg_id), reaction=[ReactionTypeEmoji(emoji=emoji)]
        )

    async def typing(self) -> None:
        await self.bot.send_chat_action(self.chat_id, ChatAction.TYPING)

    async def photo(self, file_id: str) -> bytes:
        buf = await self.bot.download(file_id)
        return buf.read()
