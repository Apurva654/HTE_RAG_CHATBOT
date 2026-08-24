"""SQLite-backed authentication and private conversation storage."""

from __future__ import annotations

import hashlib
import sqlite3
import json
import secrets
from datetime import datetime, timezone
from datetime import timedelta
from pathlib import Path
from typing import Any
from contextlib import contextmanager

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


DB_PATH = Path(__file__).resolve().parent.parent / "gr_saarthi.sqlite3"
_PASSWORD_HASHER = PasswordHasher()
OTP_EXPIRY_MINUTES = 10
OTP_MAX_ATTEMPTS = 5
RESET_REQUEST_COOLDOWN_SECONDS = 60
RESET_REQUEST_WINDOW_MINUTES = 60
RESET_REQUEST_WINDOW_LIMIT = 5


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _email_key(value: str) -> str:
    return value.strip().lower()


def _identifier_hash(value: str) -> str:
    return hashlib.sha256(_email_key(value).encode("utf-8")).hexdigest()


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
                email TEXT COLLATE NOCASE,
                recovery_email TEXT COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS password_reset_otps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                otp_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                used INTEGER NOT NULL DEFAULT 0,
                verified_at TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS password_reset_requests (
                identifier_hash TEXT PRIMARY KEY,
                window_start TEXT NOT NULL,
                request_count INTEGER NOT NULL DEFAULT 0,
                last_request_at TEXT NOT NULL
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
            CREATE INDEX IF NOT EXISTS idx_password_reset_user
                ON password_reset_otps(user_id, used, expires_at);
            """
        )
        _ensure_column(connection, "users", "email", "TEXT COLLATE NOCASE")
        _ensure_column(connection, "users", "recovery_email", "TEXT COLLATE NOCASE")
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique "
            "ON users(email) WHERE email IS NOT NULL AND email <> ''"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_users_recovery_email "
            "ON users(recovery_email) WHERE recovery_email IS NOT NULL AND recovery_email <> ''"
        )


def _ensure_column(connection: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def hash_password(password: str) -> str:
    return _PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _PASSWORD_HASHER.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def create_user(username: str, password: str, email: str = "", recovery_email: str = "") -> int | None:
    normalized_email = _email_key(email) if email else None
    normalized_recovery_email = _email_key(recovery_email) if recovery_email else normalized_email
    try:
        with _connection() as connection:
            existing = connection.execute(
                """SELECT id FROM users
                   WHERE username = ?
                      OR email IN (?, ?)
                      OR recovery_email IN (?, ?)
                   LIMIT 1""",
                (
                    username.strip(),
                    normalized_email,
                    normalized_recovery_email,
                    normalized_email,
                    normalized_recovery_email,
                ),
            ).fetchone()
            if existing:
                return None
            cursor = connection.execute(
                "INSERT INTO users (username, email, recovery_email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (username.strip(), normalized_email, normalized_recovery_email, hash_password(password), _now()),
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


def get_user_profile(user_id: int) -> dict[str, Any] | None:
    with _connection() as connection:
        user = connection.execute(
            "SELECT id, username, email, recovery_email FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
    return dict(user) if user else None


def update_user_recovery_email(user_id: int, email: str, recovery_email: str) -> bool:
    normalized_email = _email_key(email)
    normalized_recovery_email = _email_key(recovery_email) if recovery_email else normalized_email
    try:
        with _connection() as connection:
            existing = connection.execute(
                """SELECT id FROM users
                   WHERE id <> ?
                     AND (email IN (?, ?) OR recovery_email IN (?, ?))
                   LIMIT 1""",
                (
                    int(user_id),
                    normalized_email,
                    normalized_recovery_email,
                    normalized_email,
                    normalized_recovery_email,
                ),
            ).fetchone()
            if existing:
                return False
            cursor = connection.execute(
                "UPDATE users SET email = ?, recovery_email = ? WHERE id = ?",
                (normalized_email, normalized_recovery_email, int(user_id)),
            )
        return cursor.rowcount == 1
    except sqlite3.IntegrityError:
        return False


def get_user_for_password_reset(identifier: str) -> dict[str, Any] | None:
    normalized = _email_key(identifier)
    with _connection() as connection:
        user = connection.execute(
            """SELECT id, username, email, recovery_email FROM users
               WHERE username = ? OR email = ? OR recovery_email = ?
               ORDER BY CASE WHEN recovery_email = ? THEN 0 ELSE 1 END, id
               LIMIT 1""",
            (identifier.strip(), normalized, normalized, normalized),
        ).fetchone()
    return dict(user) if user else None


def begin_password_reset(identifier: str) -> dict[str, Any]:
    """Create a short-lived OTP for a matching account without exposing account existence."""
    normalized = _email_key(identifier)
    identifier_digest = _identifier_hash(normalized)
    now = _utcnow()
    timestamp = now.isoformat(timespec="seconds")
    with _connection() as connection:
        request = connection.execute(
            "SELECT window_start, request_count, last_request_at FROM password_reset_requests WHERE identifier_hash = ?",
            (identifier_digest,),
        ).fetchone()
        if request:
            window_start = _parse_timestamp(request["window_start"]) or now
            last_request = _parse_timestamp(request["last_request_at"]) or now
            if (now - last_request).total_seconds() < RESET_REQUEST_COOLDOWN_SECONDS:
                return {"created": False, "reason": "cooldown", "retry_after": RESET_REQUEST_COOLDOWN_SECONDS}
            if (now - window_start) > timedelta(minutes=RESET_REQUEST_WINDOW_MINUTES):
                window_start = now
                request_count = 1
            else:
                request_count = int(request["request_count"]) + 1
                if request_count > RESET_REQUEST_WINDOW_LIMIT:
                    return {"created": False, "reason": "rate_limited"}
            connection.execute(
                """UPDATE password_reset_requests
                   SET window_start = ?, request_count = ?, last_request_at = ?
                   WHERE identifier_hash = ?""",
                (window_start.isoformat(timespec="seconds"), request_count, timestamp, identifier_digest),
            )
        else:
            connection.execute(
                """INSERT INTO password_reset_requests
                   (identifier_hash, window_start, request_count, last_request_at)
                   VALUES (?, ?, ?, ?)""",
                (identifier_digest, timestamp, 1, timestamp),
            )

        user = connection.execute(
            """SELECT id, username, email, recovery_email FROM users
               WHERE username = ? OR email = ? OR recovery_email = ?
               ORDER BY CASE WHEN recovery_email = ? THEN 0 ELSE 1 END, id
               LIMIT 1""",
            (identifier.strip(), normalized, normalized, normalized),
        ).fetchone()
        if not user or not (user["recovery_email"] or user["email"]):
            print("Password reset requested for an identifier with no configured recovery account.")
            return {"created": False, "reason": "accepted"}

        otp = f"{secrets.randbelow(1_000_000):06d}"
        expires_at = (now + timedelta(minutes=OTP_EXPIRY_MINUTES)).isoformat(timespec="seconds")
        connection.execute(
            "UPDATE password_reset_otps SET used = 1 WHERE user_id = ? AND used = 0",
            (int(user["id"]),),
        )
        cursor = connection.execute(
            """INSERT INTO password_reset_otps
               (user_id, otp_hash, created_at, expires_at, attempts, used)
               VALUES (?, ?, ?, ?, 0, 0)""",
            (int(user["id"]), hash_password(otp), timestamp, expires_at),
        )
    return {
        "created": True,
        "otp": otp,
        "token_id": int(cursor.lastrowid),
        "recipient": user["recovery_email"] or user["email"],
        "expires_at": expires_at,
    }


def verify_password_reset_otp(identifier: str, otp: str) -> dict[str, Any]:
    normalized = _email_key(identifier)
    now = _utcnow()
    with _connection() as connection:
        user = connection.execute(
            "SELECT id FROM users WHERE username = ? OR email = ? OR recovery_email = ? LIMIT 1",
            (identifier.strip(), normalized, normalized),
        ).fetchone()
        if not user:
            return {"verified": False, "reason": "invalid"}
        token = connection.execute(
            """SELECT id, otp_hash, expires_at, attempts FROM password_reset_otps
               WHERE user_id = ? AND used = 0
               ORDER BY id DESC LIMIT 1""",
            (int(user["id"]),),
        ).fetchone()
        if not token:
            return {"verified": False, "reason": "invalid"}
        expires_at = _parse_timestamp(token["expires_at"])
        if not expires_at or now > expires_at:
            connection.execute("UPDATE password_reset_otps SET used = 1 WHERE id = ?", (int(token["id"]),))
            return {"verified": False, "reason": "expired"}
        attempts = int(token["attempts"])
        if attempts >= OTP_MAX_ATTEMPTS:
            connection.execute("UPDATE password_reset_otps SET used = 1 WHERE id = ?", (int(token["id"]),))
            return {"verified": False, "reason": "too_many_attempts"}
        if not verify_password(otp.strip(), token["otp_hash"]):
            attempts += 1
            used = 1 if attempts >= OTP_MAX_ATTEMPTS else 0
            connection.execute(
                "UPDATE password_reset_otps SET attempts = ?, used = ? WHERE id = ?",
                (attempts, used, int(token["id"])),
            )
            reason = "too_many_attempts" if used else "invalid"
            return {"verified": False, "reason": reason, "remaining_attempts": max(0, OTP_MAX_ATTEMPTS - attempts)}
        connection.execute(
            "UPDATE password_reset_otps SET verified_at = ?, attempts = ? WHERE id = ?",
            (now.isoformat(timespec="seconds"), attempts + 1, int(token["id"])),
        )
    return {"verified": True, "token_id": int(token["id"]), "user_id": int(user["id"])}


def reset_password_with_token(token_id: int, new_password: str) -> bool:
    now = _utcnow()
    with _connection() as connection:
        token = connection.execute(
            """SELECT id, user_id, expires_at, verified_at FROM password_reset_otps
               WHERE id = ? AND used = 0""",
            (int(token_id),),
        ).fetchone()
        if not token:
            return False
        expires_at = _parse_timestamp(token["expires_at"])
        if not token["verified_at"] or not expires_at or now > expires_at:
            connection.execute("UPDATE password_reset_otps SET used = 1 WHERE id = ?", (int(token_id),))
            return False
        user_id = int(token["user_id"])
        connection.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (hash_password(new_password), user_id),
        )
        connection.execute(
            "UPDATE password_reset_otps SET used = 1 WHERE user_id = ? AND used = 0",
            (user_id,),
        )
    return True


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


def delete_all_conversations(user_id: int) -> int:
    """Delete every conversation owned by a user and return the count removed."""
    with _connection() as connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE user_id = ?",
            (user_id,),
        )
    return cursor.rowcount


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
