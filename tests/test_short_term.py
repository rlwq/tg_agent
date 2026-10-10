from datetime import UTC, datetime, timedelta

from tgbot.config import Settings
from tgbot.memory.short_term import ShortTermMemory, estimate_tokens, plural
from tgbot.models import MemoryResult, Message
from tgbot.storage import Store

T0 = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)


def make(n=10, settings=None, text="ок"):
    s = Store(":memory:")
    for i in range(1, n + 1):
        s.add_message(Message(id=str(i), author="Вова", text=text, ts=T0 + timedelta(seconds=i)))
    return s, ShortTermMemory(s, settings or Settings())


def test_plural():
    assert [plural(n, "слово", "слова", "слов") for n in (1, 2, 5, 11, 12, 21, 22, 25, 111, 0)] == [
        "слово", "слова", "слов", "слов", "слов", "слово", "слова", "слов", "слов", "слов"]


def test_defaults_and_current_messages():
    s, st = make(5)
    assert st.pinned_id is None
    assert st.summary == ""
    assert [m.id for m in st.current_messages()] == ["1", "2", "3", "4", "5"]
    s.set_state("pinned_id", "3")
    s.set_state("summary", "Вова что-то сказал")
    assert [m.id for m in st.current_messages()] == ["3", "4", "5"]
    assert st.summary == "Вова что-то сказал"


def test_apply_moves_forward_and_saves():
    s, st = make(20)
    s.set_state("pinned_id", "3")
    s.set_state("summary", "старое")
    desc = st.apply(MemoryResult("15", "Вова и Тимур спорили"), chain_start_id="18")
    assert st.pinned_id == "15"
    assert st.summary == "Вова и Тимур спорили"
    assert desc == "закреплённое сдвинуто на 12 сообщений · память 4 слова"


def test_apply_backward_is_rejected():
    s, st = make(20)
    s.set_state("pinned_id", "10")
    desc = st.apply(MemoryResult("4", "новая память"), chain_start_id=None)
    assert st.pinned_id == "10"
    assert st.summary == "новая память"  # память сохраняется
    assert desc == "закреплённое не сдвинуто · память 2 слова (назад нельзя, закреплённое прежнее)"


def test_apply_clamped_to_chain_start():
    s, st = make(20)
    s.set_state("pinned_id", "2")
    desc = st.apply(MemoryResult("19", "одно"), chain_start_id="16")
    assert st.pinned_id == "16"
    assert desc == "закреплённое сдвинуто на 14 сообщений · память 1 слово (прижато к началу свежей цепочки)"


def test_apply_clamp_behind_old_pinned_keeps_old():
    s, st = make(20)
    s.set_state("pinned_id", "10")
    desc = st.apply(MemoryResult("15", "x"), chain_start_id="5")
    assert st.pinned_id == "10"
    assert "назад нельзя" in desc


def test_apply_unknown_id_keeps_old_but_saves_summary():
    s, st = make(10)
    s.set_state("pinned_id", "4")
    desc = st.apply(MemoryResult("999", "новое"), chain_start_id="8")
    assert st.pinned_id == "4"
    assert st.summary == "новое"
    assert desc == "закреплённое не сдвинуто · память 1 слово (id 999 не найден, закреплённое прежнее)"


def test_apply_without_old_pinned_counts_from_start():
    s, st = make(10)
    desc = st.apply(MemoryResult("2", "раз два три четыре пять"), chain_start_id=None)
    assert st.pinned_id == "2"
    assert desc == "закреплённое сдвинуто на 1 сообщение · память 5 слов"


def test_apply_empty_summary_keeps_old():
    s, st = make(10)
    s.set_state("summary", "важная память о чате")
    desc = st.apply(MemoryResult("5", ""), chain_start_id=None)
    assert st.summary == "важная память о чате"
    assert desc == "закреплённое сдвинуто на 4 сообщения · память 4 слова"


def test_apply_on_empty_journal():
    s, st = make(0)
    desc = st.apply(MemoryResult("1", "что-то"), chain_start_id=None)
    assert st.pinned_id is None and st.summary == "что-то"
    assert desc.startswith("закреплённое не сдвинуто · память 1 слово")


# ---------- когда запускать агента памяти о чате ----------


def test_estimate_tokens():
    s, st = make(3, text="а" * 40)
    assert estimate_tokens(st.current_messages()) == 30


def test_memory_reason_none():
    _, st = make(5)
    assert st.memory_reason() is None


def test_memory_reason_too_many_messages():
    _, st = make(40)
    assert st.memory_reason() is None  # порог строгий: ровно 40 ещё можно
    _, st = make(43)
    assert st.memory_reason() == "в текущем разговоре 43 сообщения"
    _, st = make(6, Settings(memory_max_messages=5))
    assert st.memory_reason() == "в текущем разговоре 6 сообщений"


def test_memory_reason_pinned_limits_count():
    s, st = make(43)
    s.set_state("pinned_id", "30")
    assert st.memory_reason() is None


def test_memory_reason_too_many_tokens():
    # 10 сообщений по 1360 символов = 13600 символов ≈ 3400 токенов
    _, st = make(10, text="а" * 1360)
    assert st.memory_reason() == "текущий разговор ≈3.4k токенов"
    _, st = make(1, Settings(memory_max_tokens=100), text="а" * 404)
    assert st.memory_reason() == "текущий разговор ≈101 токенов"


def test_long_pause_is_not_a_reason():
    s, st = make(3)
    s.add_message(Message(id="4", author="Тимур", text="ну что", ts=T0 + timedelta(hours=5)))
    assert st.memory_reason() is None
