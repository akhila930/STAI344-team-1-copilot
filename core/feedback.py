"""Answer feedback (thumbs up/down) stored in a small SQLite database.

One row per assistant message: message_id is UNIQUE, so submitting again updates the same row.
All functions take the database path, create the file/table on first use, and raise
FeedbackError (never silently succeed) if the input is invalid or the database fails.
"""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from core.errors import FeedbackError

RATINGS = ("positive", "negative")
MAX_COMMENT_CHARS = 2000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id  TEXT NOT NULL UNIQUE,
    rating      TEXT NOT NULL CHECK (rating IN ('positive', 'negative')),
    comment     TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
)
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    try:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute(_SCHEMA)  # creates the table on first use
        return conn
    except (sqlite3.Error, OSError) as e:
        raise FeedbackError(f"Could not open the feedback database: {e}") from e


def init_db(db_path: Path) -> None:
    """Create the database file and table if they do not exist."""
    with closing(_connect(db_path)):
        pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check_message_id(message_id) -> str:
    if not isinstance(message_id, str) or not message_id.strip():
        raise FeedbackError("A message ID is required to save feedback.")
    return message_id.strip()


def submit_feedback(db_path: Path, message_id: str, rating: str,
                    comment: Optional[str] = None) -> dict:
    """Insert feedback for a message, or update it if the message already has feedback."""
    message_id = _check_message_id(message_id)
    if rating not in RATINGS:
        raise FeedbackError(f"Rating must be one of {RATINGS}, got {rating!r}.")
    comment = (comment or "").strip() or None  # empty comment is stored as NULL
    if comment and len(comment) > MAX_COMMENT_CHARS:
        raise FeedbackError(f"Comment is too long (max {MAX_COMMENT_CHARS} characters).")

    now = _now()
    try:
        with closing(_connect(db_path)) as conn, conn:  # `with conn` = one transaction
            conn.execute(
                """
                INSERT INTO answer_feedback (message_id, rating, comment, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    rating = excluded.rating,
                    comment = excluded.comment,
                    updated_at = excluded.updated_at
                """,
                (message_id, rating, comment, now, now),
            )
    except sqlite3.Error as e:
        raise FeedbackError(f"Could not save feedback: {e}") from e
    return get_feedback(db_path, message_id)


# Updating is the same operation: the UPSERT changes the existing row instead of adding one.
update_feedback = submit_feedback


def get_feedback(db_path: Path, message_id: str) -> Optional[dict]:
    """Return the feedback for one assistant message, or None if there is none."""
    message_id = _check_message_id(message_id)
    try:
        with closing(_connect(db_path)) as conn:
            row = conn.execute(
                "SELECT * FROM answer_feedback WHERE message_id = ?", (message_id,)
            ).fetchone()
    except sqlite3.Error as e:
        raise FeedbackError(f"Could not read feedback: {e}") from e
    return dict(row) if row else None


def list_feedback(db_path: Path, rating: Optional[str] = None,
                  limit: Optional[int] = None) -> list[dict]:
    """All feedback records, newest first, for evaluation. Optionally filter by rating."""
    if rating is not None and rating not in RATINGS:
        raise FeedbackError(f"Rating must be one of {RATINGS}, got {rating!r}.")
    query, params = "SELECT * FROM answer_feedback", []
    if rating:
        query += " WHERE rating = ?"
        params.append(rating)
    query += " ORDER BY updated_at DESC, id DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))
    try:
        with closing(_connect(db_path)) as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]
    except sqlite3.Error as e:
        raise FeedbackError(f"Could not read feedback: {e}") from e



def feedback_stats(db_path: Path) -> dict:
    """Totals and positive percentage (0.0 when there is no feedback yet)."""
    try:
        with closing(_connect(db_path)) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total, "
                "COALESCE(SUM(rating = 'positive'), 0) AS positive, "
                "COALESCE(SUM(rating = 'negative'), 0) AS negative FROM answer_feedback"
            ).fetchone()
    except sqlite3.Error as e:
        raise FeedbackError(f"Could not read feedback: {e}") from e
    total, positive, negative = row["total"], row["positive"], row["negative"]
    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "positive_percentage": round(100 * positive / total, 1) if total else 0.0,
    }