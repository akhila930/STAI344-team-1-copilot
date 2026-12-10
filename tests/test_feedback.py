"""SCRUM-62 feedback storage tests. Each test uses its own temporary SQLite file."""
import sqlite3

import pytest

from core.errors import FeedbackError
from core.feedback import (feedback_stats, get_feedback, init_db, list_feedback,
                           submit_feedback, update_feedback)


@pytest.fixture
def db(tmp_path):
    return tmp_path / "nested" / "feedback.db"  # parent folder does not exist yet


def row_count(db):
    with sqlite3.connect(db) as conn:
        return conn.execute("SELECT COUNT(*) FROM answer_feedback").fetchone()[0]


def test_database_and_table_are_created_automatically(db):
    init_db(db)
    assert db.is_file()
    with sqlite3.connect(db) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(answer_feedback)")]
    assert cols == ["id", "message_id", "rating", "comment", "created_at", "updated_at"]


def test_positive_feedback_without_comment(db):
    saved = submit_feedback(db, "m1", "positive")
    assert saved["rating"] == "positive" and saved["comment"] is None
    assert saved["created_at"] and saved["updated_at"]


def test_negative_feedback_with_and_without_comment(db):
    assert submit_feedback(db, "m1", "negative", "Wrong page cited")["comment"] == "Wrong page cited"
    assert submit_feedback(db, "m2", "negative")["comment"] is None
    assert submit_feedback(db, "m3", "negative", "   ")["comment"] is None  # blank -> no comment


def test_feedback_is_stored_against_the_right_message(db):
    submit_feedback(db, "m1", "positive")
    submit_feedback(db, "m2", "negative", "bad")
    assert get_feedback(db, "m1")["rating"] == "positive"
    assert get_feedback(db, "m2")["rating"] == "negative"
    assert get_feedback(db, "never-rated") is None


def test_resubmitting_updates_the_same_row(db):
    first = submit_feedback(db, "m1", "negative", "first")
    again = submit_feedback(db, "m1", "negative", "first")
    assert row_count(db) == 1 and again["id"] == first["id"]
    assert again["created_at"] == first["created_at"]


def test_changing_rating_and_comment_updates_existing_record(db):
    first = submit_feedback(db, "m1", "negative", "not helpful")
    changed = update_feedback(db, "m1", "positive")
    assert (changed["rating"], changed["comment"], changed["id"]) == ("positive", None, first["id"])
    edited = submit_feedback(db, "m1", "negative", "actually wrong")
    assert edited["comment"] == "actually wrong" and row_count(db) == 1


def test_updated_at_changes_on_update(db, monkeypatch):
    import core.feedback as fb
    times = iter(["2026-12-09T10:00:00+00:00", "2026-12-09T11:00:00+00:00"])
    monkeypatch.setattr(fb, "_now", lambda: next(times))
    first = submit_feedback(db, "m1", "positive")
    second = submit_feedback(db, "m1", "negative", "x")
    assert second["created_at"] == first["created_at"] != second["updated_at"]


def test_list_feedback_and_filter(db):
    submit_feedback(db, "m1", "positive")
    submit_feedback(db, "m2", "negative", "bad")
    submit_feedback(db, "m3", "negative")
    rows = list_feedback(db)
    assert {r["message_id"] for r in rows} == {"m1", "m2", "m3"}
    assert set(rows[0]) == {"id", "message_id", "rating", "comment", "created_at", "updated_at"}
    assert {r["message_id"] for r in list_feedback(db, rating="negative")} == {"m2", "m3"}
    assert len(list_feedback(db, limit=1)) == 1


def test_stats(db):
    assert feedback_stats(db) == {"total": 0, "positive": 0, "negative": 0, "positive_percentage": 0.0}
    for i, r in enumerate(["positive", "positive", "positive", "negative"]):
        submit_feedback(db, f"m{i}", r)
    submit_feedback(db, "m3", "positive")  # changed rating counts once, as positive
    assert feedback_stats(db) == {"total": 4, "positive": 4, "negative": 0, "positive_percentage": 100.0}
    submit_feedback(db, "m0", "negative")
    assert feedback_stats(db)["positive_percentage"] == 75.0


@pytest.mark.parametrize("bad", ["", "up", "POSITIVE", None, 1])
def test_invalid_rating_is_rejected(db, bad):
    with pytest.raises(FeedbackError):
        submit_feedback(db, "m1", bad)
    assert not db.exists() or row_count(db) == 0


@pytest.mark.parametrize("bad", [None, "", "   ", 5])
def test_missing_message_id_is_rejected(db, bad):
    with pytest.raises(FeedbackError):
        submit_feedback(db, bad, "positive")
    with pytest.raises(FeedbackError):
        get_feedback(db, bad)



def test_overlong_comment_rejected(db):
    with pytest.raises(FeedbackError):
        submit_feedback(db, "m1", "negative", "x" * 5000)


def test_sql_injection_text_is_stored_literally(db):
    evil = "x'); DROP TABLE answer_feedback;--"
    submit_feedback(db, evil, "negative", evil)
    assert get_feedback(db, evil)["comment"] == evil and row_count(db) == 1


def test_database_errors_are_raised_not_hidden(tmp_path):
    with pytest.raises(FeedbackError):
        submit_feedback(tmp_path, "m1", "positive")  # a directory is not a database file
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(FeedbackError):
        init_db(blocker / "feedback.db")  # parent "folder" is a file