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
            tokens_cached INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, day)
        )
    """)
    if "tokens_cached" not in {row["name"] for row in conn.execute("PRAGMA table_info(turn_usage)")}:
        conn.execute("ALTER TABLE turn_usage ADD COLUMN tokens_cached INTEGER NOT NULL DEFAULT 0")
    # No foreign key: an account can be blocked before chat has ever seen it.
    conn.execute("CREATE TABLE IF NOT EXISTS blocked_users (user_id INTEGER PRIMARY KEY)")


def _day(now: float, back: int = 0) -> datetime:
    return datetime.fromtimestamp(now, _QUOTA_ZONE) - timedelta(days=back)


def reserve(user_id: int, daily_limit: int, now: float | None = None) -> str:
    """Count one message for today, unless the user is blocked ("blocked") or
    has used the day's `daily_limit` ("limit"; 0 means no limit). One
    transaction, so messages sent at once cannot pass the limit together."""
    now = time.time() if now is None else now
    day = f"{_day(now):%Y-%m-%d}"
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM blocked_users WHERE user_id = ?",
                            (user_id,)).fetchone():
                return "blocked"
            row = conn.execute("SELECT messages FROM turn_usage WHERE user_id = ? AND day = ?",
                               (user_id, day)).fetchone()
            if daily_limit > 0 and row and row["messages"] >= daily_limit:
                return "limit"
            conn.execute(
                """INSERT INTO turn_usage (user_id, day, messages) VALUES (?, ?, 1)
                   ON CONFLICT(user_id, day) DO UPDATE SET messages = messages + 1""",
                (user_id, day))
        return ""
    finally:
        conn.close()


def set_blocked(user_id: int, blocked: bool) -> None:
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("INSERT OR IGNORE INTO blocked_users (user_id) VALUES (?)" if blocked
                         else "DELETE FROM blocked_users WHERE user_id = ?", (user_id,))
    finally:
        conn.close()


def record(user_id: int, model_calls: int, tokens_in: int, tokens_out: int,
           tokens_cached: int = 0, now: float | None = None) -> None:
    """Add what a turn cost to the user's day (`reserve` counted the message).
    `tokens_cached` is the part of `tokens_in` that costs less."""
    now = time.time() if now is None else now
    numbers = [max(int(n), 0) for n in (model_calls, tokens_in, tokens_out)]
    numbers.append(min(max(int(tokens_cached), 0), numbers[1]))
    conn = db.get_connection()
    try:
        with conn:
            conn.execute(
                """INSERT INTO turn_usage
                       (user_id, day, model_calls, tokens_in, tokens_out, tokens_cached)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(user_id, day) DO UPDATE SET
                       model_calls = model_calls + excluded.model_calls,
                       tokens_in = tokens_in + excluded.tokens_in,
                       tokens_out = tokens_out + excluded.tokens_out,
                       tokens_cached = tokens_cached + excluded.tokens_cached""",
                (user_id, f"{_day(now):%Y-%m-%d}", *numbers))
    finally:
        conn.close()


def _nothing(user_id: int) -> dict:
    return {"user_id": user_id, "messages": 0, "model_calls": 0, "tokens_in": 0,
            "tokens_out": 0, "tokens_cached": 0, "web_searches": 0, "blocked": False}


def report(days: int, now: float | None = None) -> dict:
    """Totals per user over the last `days` days (today included), and today's
    model calls across everyone. It spans users: only the admin page reads it."""
    now = time.time() if now is None else now
    days = min(max(days or 1, 1), MAX_DAYS)
    today = f"{_day(now):%Y-%m-%d}"
    first = _day(now, days - 1).replace(hour=0, minute=0, second=0, microsecond=0)
    conn = db.get_connection()
    try:
        users = {row["user_id"]: {**dict(row), "web_searches": 0, "blocked": False} for row in conn.execute(
            """SELECT user_id, SUM(messages) AS messages, SUM(model_calls) AS model_calls,
                      SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out,
                      SUM(tokens_cached) AS tokens_cached
                 FROM turn_usage WHERE day >= ? AND day <= ?
             GROUP BY user_id""", (f"{first:%Y-%m-%d}", today))}
        for row in conn.execute(
                """SELECT user_id, COUNT(*) AS n FROM web_searches
                    WHERE created_at >= ? AND created_at <= ? AND NOT extra GROUP BY user_id""",
                (int(first.timestamp()), int(now))):
            users.setdefault(row["user_id"], _nothing(row["user_id"]))["web_searches"] = row["n"]
        for row in conn.execute("SELECT user_id FROM blocked_users"):
            users.setdefault(row["user_id"], _nothing(row["user_id"]))["blocked"] = True
        calls = conn.execute("SELECT COALESCE(SUM(model_calls), 0) FROM turn_usage WHERE day = ?",
                             (today,)).fetchone()[0]
    finally:
        conn.close()
    return {"users": list(users.values()), "calls_today": calls}
