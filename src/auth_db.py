"""SQLite-backed authentication and private conversation storage."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from contextlib import contextmanager

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


DB_PATH = Path(__file__).resolve().parent.parent / "gr_saarthi.sqlite3"
_PASSWORD_HASHER = PasswordHasher()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connection():
    connection = _connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db() -> None:
    """Create application tables without altering existing data."""
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
                ON conversations(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id);
            """
        )


def hash_password(password: str) -> str:
    return _PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _PASSWORD_HASHER.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def create_user(username: str, password: str) -> int | None:
    try:
        with _connection() as connection:
            cursor = connection.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username.strip(), hash_password(password), _now()),
            )
            return int(cursor.lastrowid)
    except sqlite3.IntegrityError:
        return None


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    with _connection() as connection:
        user = connection.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    if user and verify_password(password, user["password_hash"]):
        return {"id": int(user["id"]), "username": user["username"]}
    return None


def create_conversation(user_id: int, title: str = "New Chat") -> int:
    timestamp = _now()
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO conversations (user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (user_id, title[:120] or "New Chat", timestamp, timestamp),
        )
        return int(cursor.lastrowid)


def list_conversations(user_id: int) -> list[dict[str, Any]]:
    with _connection() as connection:
        rows = connection.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE user_id = ? ORDER BY updated_at DESC, id DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_conversation(user_id: int, conversation_id: int) -> dict[str, Any] | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT id, user_id, title, created_at, updated_at FROM conversations "
            "WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
    return dict(row) if row else None


def get_messages(user_id: int, conversation_id: int) -> list[dict[str, Any]]:
    if not get_conversation(user_id, conversation_id):
        return []
    with _connection() as connection:
        rows = connection.execute(
            "SELECT m.id, m.role, m.content, m.created_at FROM messages m "
            "JOIN conversations c ON c.id = m.conversation_id "
            "WHERE m.conversation_id = ? AND c.user_id = ? ORDER BY m.id",
            (conversation_id, user_id),
        ).fetchall()
    return [dict(row) for row in rows]


def get_recent_messages(user_id: int, conversation_id: int, limit: int = 8) -> list[dict[str, Any]]:
    """Load only bounded, ownership-checked context for the active conversation."""
    if not get_conversation(user_id, conversation_id):
        return []
    safe_limit = max(1, min(int(limit), 20))
    with _connection() as connection:
        rows = connection.execute(
            "SELECT m.id, m.role, m.content, m.created_at FROM messages m "
            "JOIN conversations c ON c.id = m.conversation_id "
            "WHERE m.conversation_id = ? AND c.user_id = ? ORDER BY m.id DESC LIMIT ?",
            (conversation_id, user_id, safe_limit),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def append_message(user_id: int, conversation_id: int, role: str, content: str) -> bool:
    if role not in {"user", "assistant"} or not content or not get_conversation(user_id, conversation_id):
        return False
    timestamp = _now()
    with _connection() as connection:
        connection.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, timestamp),
        )
        connection.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ? AND user_id = ?",
            (timestamp, conversation_id, user_id),
        )
    return True


def rename_conversation(user_id: int, conversation_id: int, title: str) -> bool:
    with _connection() as connection:
        cursor = connection.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
            (title.strip()[:120] or "New Chat", _now(), conversation_id, user_id),
        )
    return cursor.rowcount == 1


def delete_conversation(user_id: int, conversation_id: int) -> bool:
    with _connection() as connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
    return cursor.rowcount == 1


def history_for_user(user_id: int) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for conversation in list_conversations(user_id):
        messages = get_messages(user_id, conversation["id"])
        user_message = next((item for item in reversed(messages) if item["role"] == "user"), None)
        assistant_message = next((item for item in reversed(messages) if item["role"] == "assistant"), None)
        if user_message and assistant_message:
            history.append({
                "conversation_id": conversation["id"],
                "question": user_message["content"],
                "answer": assistant_message["content"],
                "timestamp": assistant_message["created_at"],
                "provider": "stored conversation",
                "model": "",
                "sources": [],
                "stats": {},
            })
    return history
