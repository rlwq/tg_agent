"""Запуск: python -m tgbot (настройки из .env, см. .env.example)."""

from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.types import Message as TgMessage
from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from .config import Settings
from .cyclelog import msg_ref
from .llm import AnthropicLLM
from .memory.long_term import LongTermMemory, make_embedder
from .memory.short_term import ShortTermMemory
from .orchestrator import Orchestrator
from .storage import Store
from .telegram import TelegramChat, is_ping, to_message
from .triggers import TriggerEngine


def setup_logging(settings: Settings) -> None:
    """Консоль: только читаемые блоки циклов и важные события. Технический лог: data/logs/bot.log."""
    logs = settings.data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    tech = logging.FileHandler(logs / "bot.log", encoding="utf-8")
    tech.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(tech)

    # Читаемые блоки и предупреждения бота идут ещё и в консоль; шум библиотек только в файл
    for name in ("tgbot",):
        lg = logging.getLogger(name)
        lg.addHandler(console)
    logging.getLogger("aiogram").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def main() -> None:
    load_dotenv()
    settings = Settings.from_env()
    if not settings.telegram_token or not settings.chat_id:
        sys.exit("Нужны TELEGRAM_BOT_TOKEN и CHAT_ID в .env (см. .env.example)")
    setup_logging(settings)
    log = logging.getLogger("tgbot")

    bot = Bot(settings.telegram_token)
    me = await bot.get_me()
    bot_name = me.first_name

    store = Store(settings.data_dir / "bot.sqlite3")
    stm = ShortTermMemory(store, settings)
    embedder = make_embedder(settings)
    if settings.embeddings != "hash":
        # модель грузим сразу, а не посреди первого цикла: при первом запуске она скачивается
        log.info(f"Загружаю модель эмбеддингов {settings.embeddings_model}…")
        await asyncio.to_thread(embedder.embed, ["проверка"])
        log.info("Модель эмбеддингов готова")
    ltm = LongTermMemory(store, embedder, settings)
    llm = AnthropicLLM(AsyncAnthropic())
    chat = TelegramChat(bot, settings.chat_id, me.id, bot_name)
    orch = Orchestrator(settings, store, stm, ltm, llm, chat, bot_name, settings.data_dir / "logs")
    triggers = TriggerEngine(settings, orch.fire)

    dp = Dispatcher()

    @dp.message()
    async def on_message(tg: TgMessage) -> None:
        if tg.chat.id != settings.chat_id:
            log.warning(f"Сообщение из чата {tg.chat.id} «{tg.chat.title or tg.chat.full_name}», "
                        f"а слушаю {settings.chat_id}: игнорирую. Если это нужный чат, поправь CHAT_ID в .env")
            return
        m = to_message(tg, me.id)
        store.add_message(m)
        ping = is_ping(tg, me.id, me.username or "")
        log.info(f"← {msg_ref(m)}{' · пинг' if ping else ''}")
        triggers.on_message(m, ping)

    log.info(f"Бот {bot_name} (@{me.username}) слушает чат {settings.chat_id}. "
             f"Ответчик: {settings.responder_model}, остальные: {settings.cheap_model}")
    try:
        await dp.start_polling(bot, allowed_updates=["message"])
    finally:
        triggers.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
