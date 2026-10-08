"""Связка с Telegram (aiogram 3): приём сообщений одного чата и действия бота."""

from __future__ import annotations

from datetime import UTC

from aiogram import Bot
from aiogram.types import Message as TgMessage
from aiogram.types import ReactionTypeEmoji, ReplyParameters

from .models import Message


def author_name(tg: TgMessage) -> str:
    if tg.from_user:
        return tg.from_user.full_name
    if tg.sender_chat:
        return tg.sender_chat.title or "канал"
    return "кто-то"


def message_text(tg: TgMessage) -> str:
    """Текст или подпись; для медиа без подписи короткая пометка, чтобы сообщение не потерялось."""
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


def to_message(tg: TgMessage, bot_id: int) -> Message:
    return Message(
        id=str(tg.message_id),
        author=author_name(tg),
        text=message_text(tg),
        ts=tg.date.astimezone(UTC),
        reply_to=str(tg.reply_to_message.message_id) if tg.reply_to_message else None,
        is_bot=bool(tg.from_user and tg.from_user.id == bot_id),
    )


def is_ping(tg: TgMessage, bot_id: int, bot_username: str) -> bool:
    """Пинг: упоминание @бота или ответ на сообщение бота."""
    reply = tg.reply_to_message
    if reply and reply.from_user and reply.from_user.id == bot_id:
        return True
    text = tg.text or tg.caption or ""
    for e in (tg.entities or tg.caption_entities or []):
        if e.type == "mention" and text[e.offset : e.offset + e.length].lower() == f"@{bot_username.lower()}":
            return True
        if e.type == "text_mention" and e.user and e.user.id == bot_id:
            return True
    return False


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
