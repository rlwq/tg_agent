from datetime import UTC, datetime, timedelta

from tgbot.config import Settings
from tgbot.memory.short_term import ShortTermMemory
from tgbot.models import MemoryResult, Message, Topic
from tgbot.storage import Store

T0 = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)


def make(n=10, settings=None, text="ок"):
    s = Store(":memory:")
    for i in range(1, n + 1):
        s.add_message(Message(id=str(i), author="Вова", text=text, ts=T0 + timedelta(seconds=i)))
    return s, ShortTermMemory(s, settings or Settings())


def topic(title):
    return Topic(title=title, who_said_what="Вова: что-то", from_ts="12:00", to_ts="12:05")


def test_defaults_and_current_messages():
    s, st = make(5)
    assert st.pinned_id is None
    assert st.summary == []
    assert [m.id for m in st.current_messages()] == ["1", "2", "3", "4", "5"]
    s.set_state("pinned_id", "3")
    assert [m.id for m in st.current_messages()] == ["3", "4", "5"]


def test_apply_moves_forward_and_saves():
    s, st = make(20)
    s.set_state("pinned_id", "3")
    s.set_state("summary", [{"title": "Матч", "who_said_what": "", "from_ts": "", "to_ts": ""}])
    desc = st.apply(MemoryResult("15", [topic("Матч"), topic("Планы на выходные")]), chain_start_id="18")
    assert st.pinned_id == "15"
    assert [t.title for t in st.summary] == ["Матч", "Планы на выходные"]
    assert desc == "закреплённое сдвинуто на 12 сообщений · новая тема «Планы на выходные»"


def test_apply_backward_is_rejected():
    s, st = make(20)
    s.set_state("pinned_id", "10")
    desc = st.apply(MemoryResult("4", [topic("A")]), chain_start_id=None)
    assert st.pinned_id == "10"
    assert st.summary == [topic("A")]  # сводка сохраняется
    assert desc.startswith("закреплённое не сдвинуто")
    assert "назад нельзя" in desc


def test_apply_clamped_to_chain_start():
    s, st = make(20)
    s.set_state("pinned_id", "2")
    desc = st.apply(MemoryResult("19", []), chain_start_id="16")
    assert st.pinned_id == "16"
    assert desc == "закреплённое сдвинуто на 14 сообщений · сводка обновлена (прижато к началу свежей цепочки)"


def test_apply_unknown_id_keeps_old_but_saves_summary():
    s, st = make(10)
    s.set_state("pinned_id", "4")
    desc = st.apply(MemoryResult("999", [topic("Новое")]), chain_start_id="8")
    assert st.pinned_id == "4"
    assert st.summary == [topic("Новое")]
    assert desc.startswith("закреплённое не сдвинуто · новая тема «Новое»")
    assert "999" in desc


def test_apply_without_old_pinned_counts_from_start():
    s, st = make(10)
    desc = st.apply(MemoryResult("2", []), chain_start_id=None)
    assert st.pinned_id == "2"
    assert desc == "закреплённое сдвинуто на 1 сообщение · сводка обновлена"


def test_apply_many_new_topics():
    s, st = make(5)
    desc = st.apply(MemoryResult("1", [topic("А"), topic("Б"), topic("В"), topic("Г")]), chain_start_id=None)
    assert desc == "закреплённое не сдвинуто · новые темы «А», «Б», +2"


def test_safety_none():
    _, st = make(5)
    assert st.safety_reason() is None


def test_safety_too_many_messages():
    _, st = make(43)
    assert st.safety_reason() == "в текущем разговоре 43 сообщения"


def test_safety_pinned_limits_count():
    s, st = make(43)
    s.set_state("pinned_id", "30")
    assert st.safety_reason() is None


def test_safety_too_many_tokens():
    # 10 сообщений по 1360 символов = 13600 символов ≈ 3400 токенов
    _, st = make(10, text="а" * 1360)
    assert st.safety_reason() == "текущий разговор ≈3.4k токенов"


def test_safety_long_pause():
    s, st = make(3)
    s.add_message(Message(id="4", author="Тимур", text="ну что", ts=T0 + timedelta(seconds=3, hours=2, minutes=15)))
    assert st.safety_reason() == "пауза 2 ч 15 мин перед последним сообщением"


def test_safety_short_pause_ignored():
    s, st = make(3)
    s.add_message(Message(id="4", author="Тимур", text="ну что", ts=T0 + timedelta(hours=1)))
    assert st.safety_reason() is None
