"""
feedback.py — Stores answer ratings and unanswered questions (SQLite).

This is what tells a maintainer where the knowledge base has gaps. No names,
IP addresses or other identifiers are stored with a question.
"""

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

DB_FILE = os.path.join("data", "feedback.db")
MAX_ROWS = 20_000  # stop growing rather than fill a small disk


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_FILE) or ".", exist_ok=True)
    db = sqlite3.connect(DB_FILE, timeout=5)
    db.execute(
        "CREATE TABLE IF NOT EXISTS events "
        "(id INTEGER PRIMARY KEY, at TEXT, kind TEXT, question TEXT, answer TEXT)"
    )
    return db


def record(kind: str, question: str, answer: str = "") -> None:
    """kind: "up", "down", "web" (not in the KB) or "unanswered"."""
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT INTO events (at, kind, question, answer) VALUES (?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), kind, question, answer),
        )
        db.execute("DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - ?", (MAX_ROWS,))


def summary(limit: int = 50) -> dict:
    with closing(_connect()) as db:
        counts = dict(db.execute("SELECT kind, COUNT(*) FROM events GROUP BY kind"))
        rows = db.execute(
            "SELECT at, kind, question, answer FROM events WHERE kind != 'up' ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return {"counts": counts, "needs_attention": [dict(zip(("at", "kind", "question", "answer"), r)) for r in rows]}
