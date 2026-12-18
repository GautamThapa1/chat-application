"""What each user used, per day: counts only, never a word of a message.

The day is Pacific time, when Gemini's free daily quota resets."""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from backend.chat import db

_QUOTA_ZONE = ZoneInfo("America/Los_Angeles")
MAX_DAYS = 31


def create_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS turn_usage (
            user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            day         TEXT NOT NULL,
            messages    INTEGER NOT NULL DEFAULT 0,
            model_calls INTEGER NOT NULL DEFAULT 0,
            tokens_in   INTEGER NOT NULL DEFAULT 0,
            tokens_out  INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, day)
        )
    """)


def _day(now: float, back: int = 0) -> datetime:
    return datetime.fromtimestamp(now, _QUOTA_ZONE) - timedelta(days=back)


def record(user_id: int, model_calls: int, tokens_in: int, tokens_out: int,
           now: float | None = None) -> None:
    """Add one turn to the user's day."""
    now = time.time() if now is None else now
    numbers = [max(int(n), 0) for n in (model_calls, tokens_in, tokens_out)]
    conn = db.get_connection()
    try:
        with conn:
            conn.execute(
                """INSERT INTO turn_usage
                       (user_id, day, messages, model_calls, tokens_in, tokens_out)
                   VALUES (?, ?, 1, ?, ?, ?)
                   ON CONFLICT(user_id, day) DO UPDATE SET
                       messages = messages + 1,
                       model_calls = model_calls + excluded.model_calls,
                       tokens_in = tokens_in + excluded.tokens_in,
                       tokens_out = tokens_out + excluded.tokens_out""",
                (user_id, f"{_day(now):%Y-%m-%d}", *numbers))
    finally:
        conn.close()


def report(days: int, now: float | None = None) -> dict:
    """Totals per user over the last `days` days (today included), and today's
    model calls across everyone. It spans users: only the admin page reads it."""
    now = time.time() if now is None else now
    days = min(max(days or 1, 1), MAX_DAYS)
    today = f"{_day(now):%Y-%m-%d}"
    first = _day(now, days - 1).replace(hour=0, minute=0, second=0, microsecond=0)
    conn = db.get_connection()
    try:
        users = {row["user_id"]: {**dict(row), "web_searches": 0} for row in conn.execute(
            """SELECT user_id, SUM(messages) AS messages, SUM(model_calls) AS model_calls,
                      SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out
                 FROM turn_usage WHERE day >= ? AND day <= ?
             GROUP BY user_id""", (f"{first:%Y-%m-%d}", today))}
        for row in conn.execute(
                """SELECT user_id, COUNT(*) AS n FROM web_searches
                    WHERE created_at >= ? AND created_at <= ? GROUP BY user_id""",
                (int(first.timestamp()), int(now))):
            users.setdefault(row["user_id"], {
                "user_id": row["user_id"], "messages": 0, "model_calls": 0,
                "tokens_in": 0, "tokens_out": 0, "web_searches": 0})["web_searches"] = row["n"]
        calls = conn.execute("SELECT COALESCE(SUM(model_calls), 0) FROM turn_usage WHERE day = ?",
                             (today,)).fetchone()[0]
    finally:
        conn.close()
    return {"users": list(users.values()), "calls_today": calls}
