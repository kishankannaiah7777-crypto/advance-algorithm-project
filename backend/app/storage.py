from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .schemas import HistoryPage, HistoryRecord, HistoryStats, Prediction


def db_path() -> Path:
    path = Path(os.getenv("DATABASE_PATH", "backend/data/history.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def connect():
    connection = sqlite3.connect(db_path())
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def initialize() -> None:
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            file_name TEXT NOT NULL,
            accepted INTEGER NOT NULL,
            crop TEXT,
            condition TEXT,
            confidence REAL,
            energy_score REAL,
            mahalanobis_distance REAL,
            rejection_reason TEXT,
            inference_time_ms REAL,
            is_mock INTEGER NOT NULL
        )""")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(predictions)")}
        if "rejection_kind" not in columns:
            db.execute("ALTER TABLE predictions ADD COLUMN rejection_kind TEXT")
        if "photo_subject" not in columns:
            db.execute("ALTER TABLE predictions ADD COLUMN photo_subject TEXT")


def save(file_name: str, result: Prediction) -> HistoryRecord:
    created_at = datetime.now(timezone.utc).isoformat()
    data = result.model_dump()
    with connect() as db:
        cursor = db.execute("""INSERT INTO predictions
            (created_at, file_name, accepted, crop, condition, confidence,
             energy_score, mahalanobis_distance, rejection_reason,
             inference_time_ms, is_mock, rejection_kind, photo_subject) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (created_at, file_name, int(result.accepted), data["crop"],
             data["condition"], data["confidence"], data["energy_score"],
             data["mahalanobis_distance"], data["rejection_reason"],
             data["inference_time_ms"], int(result.is_mock), result.rejection_kind, result.photo_subject))
        record_id = cursor.lastrowid
    return HistoryRecord(id=record_id, created_at=created_at, file_name=file_name, **data)


def list_history(status: str | None, limit: int, offset: int) -> HistoryPage:
    where = " WHERE accepted = ?" if status in ("accepted", "rejected") else ""
    params = (1 if status == "accepted" else 0,) if where else ()
    if status in ("irrelevant", "withheld"):
        where = " WHERE accepted = 0 AND COALESCE(rejection_kind, 'withheld') = ?"
        params = (status,)
    with connect() as db:
        total = db.execute("SELECT COUNT(*) FROM predictions" + where, params).fetchone()[0]
        rows = db.execute("SELECT * FROM predictions" + where +
                          " ORDER BY id DESC LIMIT ? OFFSET ?", (*params, limit, offset)).fetchall()
    return HistoryPage(items=[HistoryRecord(**dict(row)) for row in rows],
                       total=total, limit=limit, offset=offset)


def stats() -> HistoryStats:
    with connect() as db:
        row = db.execute("""SELECT COUNT(*) AS total,
            COALESCE(SUM(accepted),0) AS accepted,
            COALESCE(SUM(1-accepted),0) AS rejected,
            COALESCE(SUM(is_mock),0) AS mock FROM predictions""").fetchone()
    return HistoryStats(**dict(row))
