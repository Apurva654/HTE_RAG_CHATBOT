"""SQLite-backed authentication and private conversation storage."""

from __future__ import annotations

import sqlite3
import json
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
            CREATE TABLE IF NOT EXISTS response_feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                conversation_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                rating TEXT NOT NULL CHECK (rating IN ('helpful', 'not_helpful')),
                reason TEXT,
                comment TEXT,
                question TEXT,
                provider TEXT,
                model TEXT,
                response_language TEXT,
                retrieval_relevance REAL,
                answer_support_status TEXT,
                source_document_ids TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (user_id, message_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
                ON conversations(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id);
            CREATE INDEX IF NOT EXISTS idx_feedback_conversation
                ON response_feedback(user_id, conversation_id, message_id);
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
    return append_message_with_id(user_id, conversation_id, role, content) is not None


def append_message_with_id(user_id: int, conversation_id: int, role: str, content: str) -> int | None:
    if role not in {"user", "assistant"} or not content or not get_conversation(user_id, conversation_id):
        return None
    timestamp = _now()
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, timestamp),
        )
        connection.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ? AND user_id = ?",
            (timestamp, conversation_id, user_id),
        )
    return int(cursor.lastrowid)


def get_feedback(user_id: int, message_id: int) -> dict[str, Any] | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM response_feedback WHERE user_id = ? AND message_id = ?",
            (user_id, message_id),
        ).fetchone()
    if not row:
        return None
    feedback = dict(row)
    try:
        feedback["reasons"] = json.loads(feedback.get("reason") or "[]")
    except (TypeError, json.JSONDecodeError):
        feedback["reasons"] = [feedback["reason"]] if feedback.get("reason") else []
    try:
        feedback["source_document_ids"] = json.loads(feedback.get("source_document_ids") or "[]")
    except (TypeError, json.JSONDecodeError):
        feedback["source_document_ids"] = []
    return feedback


def get_feedback_for_messages(user_id: int, message_ids: list[int]) -> dict[int, dict[str, Any]]:
    safe_ids = [int(item) for item in message_ids if item is not None]
    if not safe_ids:
        return {}
    placeholders = ",".join("?" for _ in safe_ids)
    with _connection() as connection:
        rows = connection.execute(
            f"SELECT * FROM response_feedback WHERE user_id = ? AND message_id IN ({placeholders})",
            [user_id, *safe_ids],
        ).fetchall()
    return {int(row["message_id"]): get_feedback(user_id, int(row["message_id"])) for row in rows}


def save_response_feedback(
    user_id: int,
    conversation_id: int,
    message_id: int,
    rating: str,
    reasons: list[str] | None = None,
    comment: str = "",
    question: str = "",
    provider: str = "",
    model: str = "",
    response_language: str = "en",
    retrieval_relevance: float | None = None,
    answer_support_status: str = "",
    source_document_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    if rating not in {"helpful", "not_helpful"}:
        raise ValueError("Unsupported feedback rating")
    if not get_conversation(user_id, conversation_id):
        return None
    with _connection() as connection:
        message = connection.execute(
            """SELECT m.id FROM messages m
               JOIN conversations c ON c.id = m.conversation_id
               WHERE m.id = ? AND m.conversation_id = ?
                 AND c.user_id = ? AND m.role = 'assistant'""",
            (message_id, conversation_id, user_id),
        ).fetchone()
    if not message:
        return None
    timestamp = _now()
    reason_json = json.dumps(reasons or [], ensure_ascii=False)
    source_json = json.dumps(source_document_ids or [], ensure_ascii=False)
    with _connection() as connection:
        connection.execute(
            """INSERT INTO response_feedback
            (user_id, conversation_id, message_id, rating, reason, comment, question,
             provider, model, response_language, retrieval_relevance,
             answer_support_status, source_document_ids, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, message_id) DO UPDATE SET
                conversation_id=excluded.conversation_id, rating=excluded.rating,
                reason=excluded.reason, comment=excluded.comment, question=excluded.question,
                provider=excluded.provider, model=excluded.model,
                response_language=excluded.response_language,
                retrieval_relevance=excluded.retrieval_relevance,
                answer_support_status=excluded.answer_support_status,
                source_document_ids=excluded.source_document_ids,
                updated_at=excluded.updated_at""",
            (user_id, conversation_id, message_id, rating, reason_json, comment.strip(), question,
             provider, model, response_language, retrieval_relevance, answer_support_status,
             source_json, timestamp, timestamp),
        )
    return get_feedback(user_id, message_id)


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
