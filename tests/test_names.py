"""Команда /name: таблица ник → имя, имя вместо подписи в Telegram, переименование истории."""

import json
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace

from tgbot.models import Message
from tgbot.storage import Store
from tgbot.telegram import NAME_USAGE, name_command

T0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
ADMIN = 7


def user(id, full_name, username=None):
    return SimpleNamespace(id=id, full_name=full_name, username=username)


def tg(sender, reply_to=None):
    return SimpleNamespace(from_user=sender, reply_to_message=SimpleNamespace(from_user=reply_to) if reply_to else None)


def cmd(s, args, sender=None, reply_to=None):
    return name_command(s, tg(sender or user(ADMIN, "Gleb", "gleb_o"), reply_to), args, ADMIN)


def make():
    s = Store(":memory:")
    s.add_message(Message("1", "Ignatik", "старое, до /name", T0))  # без ника
    s.add_message(Message("2", "Ignatik", "уже с ником", T0, author_tag="a_ignat"))
    s.add_message(Message("3", "Gleb", "привет", T0, author_tag="gleb_o"))
    s.add_message(Message("4", "Бот", "ответ", T0, is_bot=True))
    return s


def authors(s):
    return [m.author for m in s.messages_from(None)]


def test_name_by_tag_renames_tagged_messages_at_once():
    s = make()
    assert cmd(s, "@A_Ignat Рыжий") == "ок, @A_Ignat теперь Рыжий (переименовал 1 сообщ. в истории)"
    assert authors(s) == ["Ignatik", "Рыжий", "Gleb", "Бот"]
    assert s.names() == [("a_ignat", "Рыжий")]


def test_new_message_resolves_name_and_renames_old_by_signature():
    s = make()
    cmd(s, "@a_ignat Рыжий")
    assert s.author_name("A_Ignat", "Ignatik") == "Рыжий"  # новое сообщение — уже с именем
    assert authors(s) == ["Рыжий", "Рыжий", "Gleb", "Бот"]  # и старое без ника переименовано
    assert s.get_message("1").author_tag == "a_ignat"
    assert s.author_name("anya228", "Vera") == "Vera" and s.author_name(None, "Кто-то") == "Кто-то"


def test_tag_never_seen_is_fine():
    s = make()
    assert cmd(s, "@anya_m Мелкая") == "ок, @anya_m теперь Мелкая"
    assert s.author_name("anya_m", "Vera") == "Мелкая"


def test_self_reply_list_and_bad_input():
    s = make()
    assert cmd(s, "Глеб") == "ок, @gleb_o теперь Глеб (переименовал 1 сообщ. в истории)"
    assert cmd(s, "Рыжий", reply_to=user(8, "Ignatik", "a_ignat")).startswith("ок, @a_ignat теперь Рыжий")
    assert cmd(s, "Вася", reply_to=user(9, "Без ника")) == "у него нет ника в Telegram, задать имя не получится"
    assert cmd(s, "@gleb_o") == NAME_USAGE and cmd(s, "x" * 41) == NAME_USAGE
    assert cmd(s, None) == "@a_ignat — Рыжий\n@gleb_o — Глеб"
    assert cmd(Store(":memory:"), "").startswith("имён пока нет")


def test_only_admin():
    s = make()
    assert cmd(s, "@gleb_o Вася", sender=user(8, "Ignatik")) == "имена задаёт только админ"
    assert name_command(s, tg(user(8, "Ignatik")), "Вася", 0).startswith("команда выключена: впиши в .env ADMIN_ID=8")
    assert s.names() == []


def test_migrates_old_databases(tmp_path):
    path = tmp_path / "old.sqlite3"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE messages (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, "
               "author TEXT NOT NULL, text TEXT NOT NULL, ts TEXT NOT NULL, reply_to TEXT, "
               "is_bot INTEGER NOT NULL DEFAULT 0, author_id TEXT)")
    db.execute("CREATE TABLE people (user_id TEXT PRIMARY KEY, username TEXT, full_name TEXT NOT NULL, name TEXT)")
    db.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("INSERT INTO people VALUES ('394', 'gleb_o', 'Gleb', 'Глеб'), ('8', 'a_ignat', 'Ignatik', NULL)")
    db.execute("INSERT INTO messages (id, author, text, ts, author_id) VALUES ('1', 'Глеб', 'hi', ?, '394')", (T0.isoformat(),))
    db.execute("INSERT INTO state VALUES ('pending_names', ?)", (json.dumps({"anya_m": "Мелкая"}),))
    db.commit()
    db.close()
    s = Store(path)
    assert s.names() == [("anya_m", "Мелкая"), ("gleb_o", "Глеб")]
    assert s.get_message("1").author_tag == "gleb_o" and s.get_message("1").photo is None  # колонки photo
    assert s.get_message("1").forwarded_from is None  # и forwarded_from добавлены
    assert s.get_state("pending_names") is None
    assert "people" not in {r[0] for r in s.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    Store(path)  # повторное открытие уже мигрированной базы
