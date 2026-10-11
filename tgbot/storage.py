"""Хранилище SQLite: журнал сообщений, состояние (ключ → JSON) и факты."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tgbot.models import Fact, Message

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    author TEXT NOT NULL,
    text TEXT NOT NULL,
    ts TEXT NOT NULL,
    reply_to TEXT,
    is_bot INTEGER NOT NULL DEFAULT 0,
    author_tag TEXT,
    photo TEXT,
    forwarded_from TEXT
);
CREATE TABLE IF NOT EXISTS state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS names (
    tag TEXT PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS facts (
    num INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    embedding TEXT NOT NULL
);
"""

_MSG_COLS = "id, author, text, ts, reply_to, is_bot, author_tag, photo, forwarded_from"


def _now() -> datetime:
    return datetime.now(UTC)


def _dt(s: str) -> datetime:
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def _iso(d: datetime) -> str:
    return (d if d.tzinfo else d.replace(tzinfo=UTC)).isoformat()


def _msg(row: tuple) -> Message:
    id_, author, text, ts, reply_to, is_bot, author_tag, photo, forwarded_from = row
    return Message(id=id_, author=author, text=text, ts=_dt(ts), reply_to=reply_to, is_bot=bool(is_bot),
                   author_tag=author_tag, photo=photo, forwarded_from=forwarded_from)


def _fact_num(id: str) -> int | None:
    if not id.startswith("f") or not id[1:].isdigit():
        return None
    return int(id[1:])


class Store:
    """Синхронное хранилище. Порядок сообщений = порядок вставки, а не ts."""

    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(_SCHEMA)
        self._migrate()
        self.db.commit()

    def _migrate(self) -> None:
        """Старые базы: колонки author_tag, photo и forwarded_from в журнале; имена из первой версии /name
        (таблица people по id)."""
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(messages)")}
        if "author_tag" not in cols:
            self.db.execute("ALTER TABLE messages ADD COLUMN author_tag TEXT")
        if "photo" not in cols:
            self.db.execute("ALTER TABLE messages ADD COLUMN photo TEXT")
        if "forwarded_from" not in cols:
            self.db.execute("ALTER TABLE messages ADD COLUMN forwarded_from TEXT")
        tables = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "people" in tables:
            if "author_id" in cols:
                self.db.execute("UPDATE messages SET author_tag = (SELECT username FROM people "
                                "WHERE user_id = messages.author_id) WHERE author_id IS NOT NULL")
            self.db.execute("INSERT OR IGNORE INTO names (tag, name) SELECT username, name FROM people "
                            "WHERE username IS NOT NULL AND name IS NOT NULL")
            self.db.execute("DROP TABLE people")
        row = self.db.execute("SELECT value FROM state WHERE key = 'pending_names'").fetchone()
        if row:
            for tag, name in json.loads(row[0]).items():
                self.db.execute("INSERT OR IGNORE INTO names (tag, name) VALUES (?, ?)", (tag, name))
            self.db.execute("DELETE FROM state WHERE key = 'pending_names'")

    def close(self) -> None:
        self.db.close()

    # ── журнал ──

    def add_message(self, m: Message) -> None:
        """Добавляет сообщение; повтор с тем же id игнорируется."""
        self.db.execute(
            f"INSERT OR IGNORE INTO messages ({_MSG_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (m.id, m.author, m.text, _iso(m.ts), m.reply_to, int(m.is_bot), m.author_tag, m.photo, m.forwarded_from),
        )
        self.db.commit()

    def photo_seen(self, id: str, text: str | None = None) -> None:
        """Шаг «зрение» разобрался с фото: новый текст сообщения (с описанием), фото больше не ждёт.
        text=None — описать не вышло, текст остаётся прежним."""
        if text is None:
            self.db.execute("UPDATE messages SET photo = NULL WHERE id = ?", (id,))
        else:
            self.db.execute("UPDATE messages SET text = ?, photo = NULL WHERE id = ?", (text, id))
        self.db.commit()

    def get_message(self, id: str) -> Message | None:
        row = self.db.execute(f"SELECT {_MSG_COLS} FROM messages WHERE id = ?", (id,)).fetchone()
        return _msg(row) if row else None

    def position(self, id: str) -> int | None:
        """Порядковый номер сообщения в журнале (больше = позже)."""
        row = self.db.execute("SELECT seq FROM messages WHERE id = ?", (id,)).fetchone()
        return row[0] if row else None

    def messages_from(self, id: str | None) -> list[Message]:
        """От id включительно до конца; None = весь журнал. Неизвестный id → весь журнал."""
        pos = self.position(id) if id is not None else None
        rows = self.db.execute(
            f"SELECT {_MSG_COLS} FROM messages WHERE seq >= ? ORDER BY seq", (pos or 0,)
        ).fetchall()
        return [_msg(r) for r in rows]

    def last_messages(self, n: int) -> list[Message]:
        if n <= 0:
            return []
        rows = self.db.execute(
            f"SELECT {_MSG_COLS} FROM messages ORDER BY seq DESC LIMIT ?", (n,)
        ).fetchall()
        return [_msg(r) for r in reversed(rows)]

    # ── имена: ник в Telegram → имя (команда /name) ──

    def set_name(self, tag: str, name: str) -> int:
        """Имя для ника (без @, без учёта регистра). Сообщения с этим ником в журнале сразу переименовываются.
        Возвращает, сколько сообщений переименовано."""
        tag = tag.lstrip("@").lower()
        self.db.execute("INSERT INTO names (tag, name) VALUES (?, ?) ON CONFLICT(tag) DO UPDATE SET name = excluded.name",
                        (tag, name))
        cur = self.db.execute("UPDATE messages SET author = ? WHERE author_tag = ? AND is_bot = 0", (name, tag))
        self.db.commit()
        return cur.rowcount

    def delete_name(self, tag: str) -> bool:
        """Убирает имя для ника: новые сообщения снова подписываются подписью из Telegram. Уже переименованные
        сообщения в журнале остаются с именем."""
        cur = self.db.execute("DELETE FROM names WHERE tag = ?", (tag.lstrip("@").lower(),))
        self.db.commit()
        return cur.rowcount > 0

    def names(self) -> list[tuple[str, str]]:
        """(ник, имя), заданные командой /name."""
        return self.db.execute("SELECT tag, name FROM names ORDER BY tag").fetchall()

    def author_name(self, tag: str | None, full_name: str) -> str:
        """Как показывать агентам автора нового сообщения: имя для его ника или подпись в Telegram.
        Если имя есть, старые сообщения этого человека (сохранённые без ника) переименовываются по подписи."""
        row = self.db.execute("SELECT name FROM names WHERE tag = ?", ((tag or "").lower(),)).fetchone() if tag else None
        if row is None:
            return full_name
        self.db.execute("UPDATE messages SET author = ?, author_tag = ? WHERE author_tag IS NULL AND is_bot = 0 "
                        "AND author = ?", (row[0], tag.lower(), full_name))
        self.db.commit()
        return row[0]

    # ── состояние ──

    def get_state(self, key: str, default: Any = None) -> Any:
        row = self.db.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_state(self, key: str, value: Any) -> None:
        self.db.execute(
            "INSERT INTO state (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value, ensure_ascii=False)),
        )
        self.db.commit()

    # ── факты ──

    def add_fact(self, text: str, embedding: list[float]) -> Fact:
        now = _iso(_now())
        cur = self.db.execute(
            "INSERT INTO facts (text, created_at, updated_at, embedding) VALUES (?, ?, ?, ?)",
            (text, now, now, json.dumps(list(embedding))),
        )
        self.db.commit()
        return Fact(id=f"f{cur.lastrowid}", text=text, created_at=_dt(now), updated_at=_dt(now))

    def update_fact(self, id: str, text: str, embedding: list[float]) -> Fact | None:
        num = _fact_num(id)
        if num is None:
            return None
        cur = self.db.execute(
            "UPDATE facts SET text = ?, embedding = ?, updated_at = ? WHERE num = ?",
            (text, json.dumps(list(embedding)), _iso(_now()), num),
        )
        self.db.commit()
        return self.get_fact(id) if cur.rowcount else None

    def delete_fact(self, id: str) -> bool:
        num = _fact_num(id)
        if num is None:
            return False
        cur = self.db.execute("DELETE FROM facts WHERE num = ?", (num,))
        self.db.commit()
        return cur.rowcount > 0

    def get_fact(self, id: str) -> Fact | None:
        num = _fact_num(id)
        if num is None:
            return None
        row = self.db.execute(
            "SELECT num, text, created_at, updated_at FROM facts WHERE num = ?", (num,)
        ).fetchone()
        if not row:
            return None
        return Fact(id=f"f{row[0]}", text=row[1], created_at=_dt(row[2]), updated_at=_dt(row[3]))

    def all_facts(self) -> list[tuple[Fact, list[float]]]:
        rows = self.db.execute(
            "SELECT num, text, created_at, updated_at, embedding FROM facts ORDER BY num"
        ).fetchall()
        return [
            (Fact(id=f"f{n}", text=t, created_at=_dt(c), updated_at=_dt(u)), json.loads(e))
            for n, t, c, u, e in rows
        ]
