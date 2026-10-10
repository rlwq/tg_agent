"""Тесты читаемого и подробного лога цикла."""

import json
import logging
from datetime import UTC, datetime

import pytest

from tgbot import cyclelog
from tgbot.cyclelog import CycleLog, describe_trigger, fmt_cost, fmt_duration, fmt_tokens, msg_ref, quote
from tgbot.models import LLMCall, Message, Trigger, TriggerKind


def local_at(h, m, s) -> datetime:
    """Момент, который в поясе чата (в тестах UTC) показывает h:m:s."""
    return datetime.now(UTC).replace(hour=h, minute=m, second=s, microsecond=0)  # заголовок — в поясе чата (в тестах UTC)


@pytest.fixture
def clock(monkeypatch):
    """Подменяем monotonic: t[0] — текущее «время»."""
    t = [100.0]
    monkeypatch.setattr(cyclelog.time, "monotonic", lambda: t[0])
    return t


def call(step, inp, out, cost=None, read=0, write=0) -> LLMCall:
    return LLMCall(step=step, model="m", system="сис", prompt="промпт", raw="{}", parsed={"ок": "да"},
                   input_tokens=inp, output_tokens=out, cache_read_tokens=read, cache_write_tokens=write,
                   cost_usd=cost, duration_s=1.0)


def test_quote_and_ref():
    assert quote("кто\nвыиграет?") == "«кто выиграет?»"
    long = "а" * 100
    q = quote(long)
    assert len(q) == 62 and q.endswith("…»")
    m = Message(id="1", author="Вова", text="кто выиграет?", ts=datetime.now(UTC))
    assert msg_ref(m) == "Вова «кто выиграет?»"


def test_describe_trigger():
    now = datetime.now(UTC)
    assert describe_trigger(Trigger(TriggerKind.AFTER_SILENCE, now, pause_s=7800)) == \
        "первое сообщение после молчания (2 ч 10 мин)"
    assert describe_trigger(Trigger(TriggerKind.BURST_PAUSE, now, chain_len=9, pause_s=17.2)) == \
        "пауза после цепочки (17 с, 9 сообщений)"
    assert describe_trigger(Trigger(TriggerKind.BURST_N, now, chain_len=15)) == \
        "каждые 15 сообщений в цепочке"


def test_fmt_tokens():
    assert fmt_tokens(950) == "950"
    assert fmt_tokens(6800) == "6.8k"
    assert fmt_tokens(12345) == "12.3k"


def test_fmt_cost_and_duration():
    assert fmt_cost(0.0123) == "$0.012"
    assert fmt_cost(0.001) == "$0.001"
    assert fmt_cost(0.00042) == "$0.0004"
    assert fmt_cost(0) == "$0.0000"
    assert fmt_cost(1.5) == "$1.500"
    assert fmt_duration(17.4) == "17 с"
    assert fmt_duration(300) == "5 мин"
    assert fmt_duration(7200) == "2 ч"


def test_full_block(tmp_path, clock, caplog):
    trig = Trigger(TriggerKind.BURST_PAUSE, local_at(18, 42, 7), chain_start_id="120", chain_len=9, pause_s=17)
    log = CycleLog(128, trig, tmp_path, logging.getLogger("test.cycle"))
    m = Message(id="125", author="Вова", text="кто выиграет?", ts=datetime.now(UTC))
    log.step("агент памяти о чате", "закреплённое сдвинуто на 12 сообщений · память 120 слов",
             "повод: в текущем разговоре 41 сообщение")
    log.step("фильтр", "дальше")
    log.step("запросы", "«Вова», «Спартак», «ЦСКА», +2")
    log.step("поиск", "4 факта: «Вова болеет за Спартак», «Тимур болеет за ЦСКА», +2")
    log.step("ответчик", f"answer → {msg_ref(m)}", quote("Ставлю на ничью, оба в плохой форме"))
    log.step("запомнить", "+ «Вова спорит с Тимуром на пиво об исходе матчей»")
    log.calls(call("filter", 1000, 100, 0.002, read=500), call("responder", 4000, 200, 0.0103, write=1000))
    log.data("facts", ["f1", "f2"])
    clock[0] += 4.1
    with caplog.at_level(logging.INFO, logger="test.cycle"):
        block = log.finish()

    expected = (
        "── 18:42:07 · цикл #128 · триггер: пауза после цепочки (17 с, 9 сообщений) ──\n"
        "агент памяти о чате закреплённое сдвинуто на 12 сообщений · память 120 слов\n"
        "             повод: в текущем разговоре 41 сообщение\n"
        "фильтр       дальше\n"
        "запросы      «Вова», «Спартак», «ЦСКА», +2\n"
        "поиск        4 факта: «Вова болеет за Спартак», «Тимур болеет за ЦСКА», +2\n"
        "ответчик     answer → Вова «кто выиграет?»\n"
        "             «Ставлю на ничью, оба в плохой форме»\n"
        "запомнить    + «Вова спорит с Тимуром на пиво об исходе матчей»\n"
        "итого        4.1 с · 6.8k токенов · $0.012 · подробно: details/128.json"
    )
    assert block == expected
    assert caplog.records[-1].getMessage() == expected  # одним сообщением
    assert (tmp_path / "readable.log").read_text(encoding="utf-8") == expected + "\n\n"

    raw = (tmp_path / "details" / "128.json").read_text(encoding="utf-8")
    assert "\n  " in raw and "фильтр" in raw  # отступы и ensure_ascii=False
    d = json.loads(raw)
    assert d["cycle"] == 128 and d["tokens"] == 6800
    assert d["trigger"]["kind"] == "burst_pause"
    assert [s["step"] for s in d["steps"]] == ["filter", "responder"]
    assert d["steps"][0]["prompt"] == "промпт"
    assert d["cost_usd"] == 0.0123
    assert d["steps"][0]["cost_usd"] == 0.002 and d["steps"][0]["cache_read_tokens"] == 500
    assert d["steps"][1]["cache_write_tokens"] == 1000 and d["steps"][1]["input_tokens"] == 4000
    assert d["readable"] == expected.splitlines()
    assert d["data"]["facts"] == ["f1", "f2"]


def test_skip_is_two_lines(tmp_path, clock):
    trig = Trigger(TriggerKind.BURST_N, local_at(9, 5, 0), chain_len=15)
    log = CycleLog(7, trig, tmp_path, logging.getLogger("test.cycle"))
    log.step("фильтр", "молчим · болтают между собой, к боту не обращались")
    log.calls(call("filter", 800, 50, 0.00012))
    clock[0] += 0.6
    block = log.finish(compact=True)
    assert block == (
        "── 09:05:00 · цикл #7 · триггер: каждые 15 сообщений в цепочке ──\n"
        "фильтр       молчим · болтают между собой, к боту не обращались · 0.6 с · $0.0001"
    )
    assert (tmp_path / "details" / "7.json").exists()  # детали всё равно пишутся


def test_error_line(tmp_path, clock):
    log = CycleLog(3, Trigger(TriggerKind.BURST_N, datetime.now(UTC)), tmp_path, logging.getLogger("t"))
    log.error("фильтр", "невалидный JSON после повтора · молчим")
    log.calls(call("filter", 10, 1))  # цена неизвестна → в сумме 0
    block = log.finish()
    assert "\nфильтр       ОШИБКА · невалидный JSON после повтора · молчим\n" in block
    assert block.splitlines()[-1] == "итого        0.0 с · 11 токенов · $0.0000 · подробно: details/3.json"
    d = json.loads((tmp_path / "details" / "3.json").read_text(encoding="utf-8"))
    assert d["cost_usd"] == 0 and d["steps"][0]["cost_usd"] is None


def test_compact_without_lines(tmp_path, clock):
    log = CycleLog(4, Trigger(TriggerKind.BURST_N, local_at(9, 5, 0)), tmp_path, logging.getLogger("t"))
    clock[0] += 1.3
    block = log.finish(compact=True)
    assert block.splitlines()[1] == "итого        1.3 с · $0.0000"
