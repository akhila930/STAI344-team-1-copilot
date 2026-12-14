"""SQLite persistence for chat sessions and messages."""
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from core.config import ROOT

DEFAULT_DB_PATH = ROOT / "data" / "chat_history.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatStorage:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chat_messages (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(session_id) REFERENCES chat_sessions(session_id)
                        ON DELETE CASCADE
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created "
                "ON chat_messages(session_id, created_at, message_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated "
                "ON chat_sessions(updated_at)"
            )

    def create_session(self, title: str = "New chat") -> str:
        session_id = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO chat_sessions(session_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, title.strip() or "New chat", now, now),
            )
        return session_id

    def list_sessions(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT session_id, title, created_at, updated_at "
                "FROM chat_sessions ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def load_messages(self, session_id: str) -> list[dict]:
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM chat_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not exists:
                return []
            rows = connection.execute(
                "SELECT message_id, session_id, role, content, created_at, metadata_json "
                "FROM chat_messages WHERE session_id = ? "
                "ORDER BY created_at ASC, rowid ASC",
                (session_id,),
            ).fetchall()
        messages = []
        for row in rows:
            item = dict(row)
            try:
                item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                item["metadata"] = {}
            messages.append(item)
        return messages

    def save_message(
        self, session_id: str, role: str, content: str,
        metadata: Optional[dict] = None,
    ) -> str:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("message content cannot be empty")
        message_id = str(uuid.uuid4())
        now = _utc_now()
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM chat_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not exists:
                raise ValueError(f"Unknown conversation: {session_id}")
            connection.execute(
                "INSERT INTO chat_messages "
                "(message_id, session_id, role, content, created_at, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (message_id, session_id, role, content.strip(), now, metadata_json),
            )
            connection.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
        return message_id

    def rename_session(self, session_id: str, title: str) -> bool:
        clean_title = " ".join(title.split())[:80]
        if not clean_title:
            raise ValueError("Conversation title cannot be empty")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (clean_title, _utc_now(), session_id),
            )
        return cursor.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_sessions WHERE session_id = ?", (session_id,)
            )
        return cursor.rowcount > 0

    def update_default_title(self, session_id: str, first_message: str) -> None:
        title = " ".join(first_message.split())[:48] or "New chat"
        with self._connect() as connection:
            connection.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? "
                "WHERE session_id = ? AND title = 'New chat'",
                (title, _utc_now(), session_id),
            )


# Functional interface matching the project requirements.
def create_session(storage: ChatStorage | None = None, title: str = "New chat") -> str:
    return (storage or ChatStorage()).create_session(title)


def list_sessions(storage: ChatStorage | None = None) -> list[dict]:
    return (storage or ChatStorage()).list_sessions()


def load_messages(session_id: str, storage: ChatStorage | None = None) -> list[dict]:
    return (storage or ChatStorage()).load_messages(session_id)


def save_message(
    session_id: str, role: str, content: str,
    storage: ChatStorage | None = None, metadata: Optional[dict] = None,
) -> str:
    return (storage or ChatStorage()).save_message(session_id, role, content, metadata)


def rename_session(session_id: str, title: str, storage: ChatStorage | None = None) -> bool:
    return (storage or ChatStorage()).rename_session(session_id, title)


def delete_session(session_id: str, storage: ChatStorage | None = None) -> bool:
    return (storage or ChatStorage()).delete_session(session_id)
