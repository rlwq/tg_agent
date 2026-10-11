from datetime import UTC, datetime, timedelta

from tgbot.models import Message
from tgbot.storage import Store

T0 = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)


def msg(id, author="Вова", text="привет", minutes=0, **kw):
    return Message(id=id, author=author, text=text, ts=T0 + timedelta(minutes=minutes), **kw)


def test_journal_order_is_insertion_not_ts():
    s = Store(":memory:")
    # ts нарочно убывают: порядок должен быть по вставке
    for i, id in enumerate(["10", "5", "7", "3"]):
        s.add_message(msg(id, minutes=-i))
    assert [m.id for m in s.messages_from(None)] == ["10", "5", "7", "3"]
    assert [m.id for m in s.messages_from("5")] == ["5", "7", "3"]
    assert [m.id for m in s.last_messages(2)] == ["7", "3"]
    assert [m.id for m in s.last_messages(10)] == ["10", "5", "7", "3"]
    assert [m.id for m in s.messages_from("nope")] == ["10", "5", "7", "3"]  # неизвестный id → весь журнал
    assert s.last_messages(0) == []
    assert s.position("5") < s.position("7") < s.position("3")
    assert s.position("nope") is None


def test_add_message_idempotent_and_roundtrip():
    s = Store(":memory:")
    m = msg("1", text="как дела", reply_to="0", is_bot=False)
    s.add_message(m)
    s.add_message(msg("1", text="другой текст"))
    assert len(s.messages_from(None)) == 1
    got = s.get_message("1")
    assert got == m
    assert got.ts.tzinfo is not None
    assert s.get_message("2") is None


def test_state_json():
    s = Store(":memory:")
    assert s.get_state("x") is None
    assert s.get_state("x", 5) == 5
    s.set_state("x", {"a": [1, "тема"]})
    s.set_state("x", {"a": [2]})
    assert s.get_state("x") == {"a": [2]}


def test_facts_crud():
    s = Store(":memory:")
    f1 = s.add_fact("Вова болеет за Спартак", [1.0, 0.0])
    f2 = s.add_fact("Тимур болеет за ЦСКА", [0.0, 1.0])
    assert f1.id == "f1" and f2.id == "f2"
    assert f1.created_at == f1.updated_at and f1.created_at.tzinfo is not None
    upd = s.update_fact("f1", "Вова болеет за Зенит", [0.5, 0.5])
    assert upd.text == "Вова болеет за Зенит" and upd.created_at == f1.created_at
    assert s.update_fact("f99", "x", [0.0]) is None
    assert s.update_fact("bad", "x", [0.0]) is None
    assert s.delete_fact("f2") is True
    assert s.delete_fact("f2") is False
    assert s.get_fact("f2") is None
    f3 = s.add_fact("новый", [0.1, 0.2])
    assert f3.id == "f3"  # id не переиспользуются
    assert [(f.id, e) for f, e in s.all_facts()] == [("f1", [0.5, 0.5]), ("f3", [0.1, 0.2])]


def test_file_persistence(tmp_path):
    p = tmp_path / "sub" / "bot.db"
    s = Store(p)
    s.add_message(msg("1"))
    s.set_state("pinned_id", "1")
    s.close()
    s2 = Store(p)
    assert s2.get_message("1") is not None
    assert s2.get_state("pinned_id") == "1"


def test_photo_waits_until_seen():
    s = Store(":memory:")
    s.add_message(msg("1", text="[фото] смотрите", photo="file-1", forwarded_from="Игнат"))
    s.add_message(msg("2", text="[фото]", photo="file-2"))
    assert s.get_message("1").photo == "file-1" and s.get_message("1").forwarded_from == "Игнат"
    s.photo_seen("1", "[фото: кот на диване] смотрите")
    seen = s.get_message("1")
    assert seen.text == "[фото: кот на диване] смотрите" and seen.photo is None
    s.photo_seen("2")  # описать не вышло: текст прежний, фото больше не ждёт
    assert (s.get_message("2").text, s.get_message("2").photo) == ("[фото]", None)
