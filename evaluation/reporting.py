"""SQLite persistence for evaluation run summaries and per-question details."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from core.config import ROOT

DEFAULT_EVALUATION_DB = ROOT / "data" / "evaluation" / "evaluation_runs.db"


def _connect(db_path=DEFAULT_EVALUATION_DB):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("""CREATE TABLE IF NOT EXISTS evaluation_runs (
        run_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        dataset_name TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        results_json TEXT NOT NULL
    )""")
    return connection


def save_run(run: dict, db_path=DEFAULT_EVALUATION_DB) -> None:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT OR REPLACE INTO evaluation_runs VALUES (?, ?, ?, ?, ?)",
            (run["run_id"], run["created_at"], run["dataset_name"],
             json.dumps(run["metadata"]), json.dumps(run["config_results"])),
        )


def list_runs(db_path=DEFAULT_EVALUATION_DB, limit=50) -> list[dict]:
    with closing(_connect(db_path)) as connection, connection:
        rows = connection.execute(
            "SELECT run_id, created_at, dataset_name, metadata_json, results_json "
            "FROM evaluation_runs ORDER BY created_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [{
        "run_id": row["run_id"], "created_at": row["created_at"],
        "dataset_name": row["dataset_name"],
        "metadata": json.loads(row["metadata_json"]),
        "config_results": json.loads(row["results_json"]),
    } for row in rows]


def get_run(run_id: str, db_path=DEFAULT_EVALUATION_DB):
    with closing(_connect(db_path)) as connection, connection:
        row = connection.execute("SELECT * FROM evaluation_runs WHERE run_id = ?", (run_id,)).fetchone()
    if not row:
        return None
    return {
        "run_id": row["run_id"], "created_at": row["created_at"],
        "dataset_name": row["dataset_name"],
        "metadata": json.loads(row["metadata_json"]),
        "config_results": json.loads(row["results_json"]),
    }
