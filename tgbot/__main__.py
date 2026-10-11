"""Запуск: python -m tgbot (настройки из .env, см. .env.example).

В терминале открывается панель (tgbot/panel.py), бот работает внутри неё; закрыл панель — бот остановился.
--plain или запуск не в терминале: как раньше, блоки циклов печатаются в консоль.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from aiogram import Bot, Dispatcher
from aiogram.filters import Command, CommandObject
from aiogram.types import Message as TgMessage
from anthropic import AsyncAnthropic

from .agents.common import set_timezone
from .config import AGENTS, ENV_DIR, Settings, load_env
from .cyclelog import msg_ref
from .events import BotStarted, ChatMessage, emit, subscribe
from .llm import AnthropicLLM
from .memory.world import Embedder, WorldMemory, make_embedder
from .memory.short_term import ShortTermMemory
from .orchestrator import Orchestrator
from .journal import CycleJournal
from .storage import Store
from .telegram import TelegramChat, name_command, to_message
from .triggers import TriggerEngine


def setup_logging(settings: Settings, console: bool) -> None:
    """Технический лог: data/logs/bot.log. С console=True читаемые блоки циклов и важные события
    ещё и в консоль (режим --plain); в панели их показывает она сама."""
    logs = settings.data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    tech = logging.FileHandler(logs / "bot.log", encoding="utf-8")
    tech.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(tech)

    if console:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logging.getLogger("tgbot").addHandler(handler)
    # шум библиотек только в файл
    logging.getLogger("aiogram").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def load_embedder(settings: Settings) -> Embedder:
    """Модель эмбеддингов грузим и прогреваем до старта: при первом запуске она скачивается.
    В режиме панели это обязательно делать до её открытия: первый вызов модели создаёт межпроцессную
    блокировку (tqdm), а под Textual, который подменяет stderr, это падает с «bad value(s) in fds_to_keep»."""
    embedder = make_embedder(settings)
    if settings.embeddings != "hash":
        print(f"Загружаю модель эмбеддингов {settings.embeddings_model}…", flush=True)
        embedder.embed(["проверка"])
        logging.getLogger("tgbot").info(f"Модель эмбеддингов {settings.embeddings_model} готова")
    return embedder


async def run_bot(settings: Settings, embedder: Embedder, store: Store, handle_signals: bool = True) -> None:
    """Бот целиком: Telegram, память, агенты, триггеры. Работает, пока его не остановят.
    Каждый законченный цикл пишется в журнал циклов (data/logs/cycles.jsonl) — его читает панель."""
    log = logging.getLogger("tgbot")
    bot = Bot(settings.telegram_token)
    triggers: TriggerEngine | None = None
    unsubscribe = subscribe(CycleJournal(settings.data_dir / "logs").on_event)
    try:
        me = await bot.get_me()
        bot_name = me.first_name
        emit(BotStarted(bot_name, me.username or "", settings.chat_id,
                        {a: getattr(settings, f"{a}_model") for a in AGENTS}, settings.memory_max_messages))

        stm = ShortTermMemory(store, settings)
        world_memory = WorldMemory(store, embedder, settings)
        llm = AnthropicLLM(AsyncAnthropic(), effort=settings.effort_by_step)  # читается на каждом вызове: панель меняет на лету
        chat = TelegramChat(bot, settings.chat_id, me.id, bot_name)
        orch = Orchestrator(settings, store, stm, world_memory, llm, chat, settings.data_dir / "logs")
        triggers = TriggerEngine(settings, orch.fire)

        dp = Dispatcher()

        @dp.message(Command("name"))
        async def on_name(tg: TgMessage, command: CommandObject) -> None:
            """/name: имя участника вместо подписи. Ни команда, ни ответ на неё в журнал не попадают."""
            if tg.chat.id != settings.chat_id:
                return
            reply = name_command(store, tg, command.args, settings.admin_id)
            log.info(f"/name {command.args or ''} → {reply}")
            await tg.reply(reply)

        @dp.message()
        async def on_message(tg: TgMessage) -> None:
            if tg.chat.id != settings.chat_id:
                log.warning(f"Сообщение из чата {tg.chat.id} «{tg.chat.title or tg.chat.full_name}», "
                            f"а слушаю {settings.chat_id}: игнорирую. Если это нужный чат, поправь CHAT_ID в env/telegram.env")
                return
            author = None
            if tg.from_user and tg.from_user.id != me.id:  # имя из /name по нику, иначе подпись в Telegram
                author = store.author_name(tg.from_user.username, tg.from_user.full_name)
            m = to_message(tg, me.id, author, names=dict(store.names()))
            store.add_message(m)
            emit(ChatMessage(m))
            log.info(f"← {msg_ref(m)}")
            triggers.on_message(m)

        log.info(f"Бот {bot_name} (@{me.username}) слушает чат {settings.chat_id}. Модели: "
                 + ", ".join(f"{a}: {getattr(settings, a + '_model')} "
                             f"({getattr(settings, a + '_effort') or 'effort по умолчанию'})" for a in AGENTS))
        await dp.start_polling(bot, allowed_updates=["message"], handle_signals=handle_signals)
    finally:
        unsubscribe()
        if triggers is not None:
            triggers.close()
        await bot.session.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tgbot", description="Бот для чата друзей.")
    parser.add_argument("--plain", action="store_true", help="без панели: блоки циклов печатаются в консоль")
    args = parser.parse_args()

    load_env()
    settings = Settings.from_env()
    if not settings.telegram_token or not settings.chat_id:
        sys.exit("Нужны TELEGRAM_BOT_TOKEN в env/secrets.env и CHAT_ID в env/telegram.env (примеры рядом, *.env.example)")
    set_timezone(settings.timezone)
    tui = not args.plain and sys.stdout.isatty()
    setup_logging(settings, console=not tui)

    embedder = load_embedder(settings)  # до панели, см. load_embedder
    store = Store(settings.data_dir / "bot.sqlite3")
    if not tui:
        asyncio.run(run_bot(settings, embedder, store))
        return

    # прогресс-бары библиотек не должны ломать экран панели
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from .panel import PanelApp, PanelLogHandler  # textual грузим только для панели

    logs = settings.data_dir / "logs"
    app = PanelApp(
        CycleJournal.load(logs),  # лента продолжается с того места, где остановилась
        bot=lambda: run_bot(settings, embedder, store, handle_signals=False),
        store=store,
        logs_dir=logs,
        conversation=len(ShortTermMemory(store, settings).current_messages()),
        settings=settings,  # те же настройки, что у бота: вкладка «Модели» меняет их на лету
        env_dir=ENV_DIR,
        world_memory=WorldMemory(store, embedder, settings),  # поиск во вкладке «Память»
    )
    logging.getLogger("tgbot").addHandler(PanelLogHandler(app))
    app.run()


if __name__ == "__main__":
    main()
