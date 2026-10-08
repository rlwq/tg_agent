"""Тесты триггеров: реальный asyncio, интервалы в доли секунды."""

import asyncio
from datetime import UTC, datetime

import pytest

from tgbot.config import Settings
from tgbot.models import Message, TriggerKind
from tgbot.triggers import TriggerEngine

SILENCE = 0.3
PAUSE = 0.05


def msg(i: int, bot: bool = False) -> Message:
    return Message(id=str(i), author="Бот" if bot else "Вова", text=f"т{i}", ts=datetime.now(UTC), is_bot=bot)


@pytest.fixture
def setup():
    fired = []
    s = Settings(silence_s=SILENCE, burst_pause_s=PAUSE, burst_n=4)
    eng = TriggerEngine(s, fired.append)
    yield eng, fired
    eng.close()


async def warm(eng, fired):
    """Первое сообщение (после «молчания» с запуска) — сбрасываем его срабатывание."""
    eng.on_message(msg(0), False)
    assert [t.kind for t in fired] == [TriggerKind.AFTER_SILENCE]
    fired.clear()


async def test_bot_messages_ignored(setup):
    eng, fired = setup
    await warm(eng, fired)
    eng.on_message(msg(1, bot=True), False)
    eng.on_message(msg(2, bot=True), True)
    await asyncio.sleep(PAUSE * 3)
    assert fired == []


async def test_bot_message_does_not_reset_pause_timer(setup):
    eng, fired = setup
    await warm(eng, fired)
    eng.on_message(msg(1), False)
    await asyncio.sleep(PAUSE * 0.6)
    eng.on_message(msg(2, bot=True), False)
    await asyncio.sleep(PAUSE * 0.6)
    assert [t.kind for t in fired] == [TriggerKind.BURST_PAUSE]
    assert fired[0].chain_len == 1


async def test_ping_fires_immediately(setup):
    eng, fired = setup
    await warm(eng, fired)
    eng.on_message(msg(1), False)
    eng.on_message(msg(2), True)
    assert len(fired) == 1
    t = fired[0]
    assert t.kind == TriggerKind.PING
    assert t.chain_start_id == "1" and t.chain_len == 2
    await asyncio.sleep(PAUSE * 3)
    assert len(fired) == 1  # таймер паузы сброшен


async def test_first_message_ever_is_after_silence():
    fired = []
    eng = TriggerEngine(Settings(silence_s=SILENCE, burst_pause_s=PAUSE), fired.append)
    eng.on_message(msg(1), False)
    assert len(fired) == 1
    assert fired[0].kind == TriggerKind.AFTER_SILENCE and fired[0].pause_s is None
    eng.close()


async def test_after_silence_immediate_no_pause_wait(setup):
    eng, fired = setup
    await warm(eng, fired)
    await asyncio.sleep(SILENCE + 0.02)
    eng.on_message(msg(5), False)
    # сработало синхронно, без ожидания паузы
    assert len(fired) == 1
    t = fired[0]
    assert t.kind == TriggerKind.AFTER_SILENCE
    assert t.pause_s >= SILENCE
    assert t.chain_start_id == "5" and t.chain_len == 1
    await asyncio.sleep(PAUSE * 3)
    assert len(fired) == 1  # следом не прилетает burst_pause


async def test_burst_pause(setup):
    eng, fired = setup
    await warm(eng, fired)
    for i in (10, 11, 12):
        eng.on_message(msg(i), False)
        await asyncio.sleep(PAUSE * 0.3)
    assert fired == []  # пока сообщения идут, пауза перезапускается
    await asyncio.sleep(PAUSE * 2)
    assert len(fired) == 1
    t = fired[0]
    assert t.kind == TriggerKind.BURST_PAUSE
    assert t.chain_len == 3 and t.chain_start_id == "10"
    assert PAUSE * 0.9 <= t.pause_s < PAUSE * 3


async def test_burst_n_every_n(setup):
    eng, fired = setup
    await warm(eng, fired)
    for i in range(1, 9):  # 8 сообщений подряд без пауз, N=4
        eng.on_message(msg(i), False)
    assert [t.kind for t in fired] == [TriggerKind.BURST_N, TriggerKind.BURST_N]
    assert [(t.chain_start_id, t.chain_len) for t in fired] == [("1", 4), ("5", 4)]
    await asyncio.sleep(PAUSE * 3)
    assert len(fired) == 2  # цепочка пуста — burst_pause не срабатывает


async def test_chain_resets_after_fire(setup):
    eng, fired = setup
    await warm(eng, fired)
    eng.on_message(msg(1), False)
    eng.on_message(msg(2), True)  # ping сбросил цепочку
    eng.on_message(msg(3), False)
    eng.on_message(msg(4), False)
    await asyncio.sleep(PAUSE * 2)
    assert [t.kind for t in fired] == [TriggerKind.PING, TriggerKind.BURST_PAUSE]
    assert (fired[1].chain_start_id, fired[1].chain_len) == ("3", 2)
    # после burst_pause новая цепочка снова считается с нуля
    for i in range(5, 9):
        eng.on_message(msg(i), False)
    assert fired[-1].kind == TriggerKind.BURST_N
    assert (fired[-1].chain_start_id, fired[-1].chain_len) == ("5", 4)


async def test_close_cancels_timer(setup):
    eng, fired = setup
    await warm(eng, fired)
    eng.on_message(msg(1), False)
    eng.close()
    await asyncio.sleep(PAUSE * 2)
    assert fired == []
