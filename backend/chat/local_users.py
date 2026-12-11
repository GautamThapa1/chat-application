"""Chat's local list of users: an id and a timezone per user, nothing secret.

Users and passwords live in the auth service. Chat keeps a row per user id
because its tables point at users(id) (and cascade from it), and because the
reminder worker and other code without a request need the user's timezone.
Every RPC brings the user id and timezone the orchestrator got from auth;
``ensure`` adds the row on first contact and follows a timezone change
(converting that user's old date-only tasks, as setting a timezone always did).
"""

from __future__ import annotations

import threading
import time

from backend.chat import db

REFRESH_SECONDS = 60  # at most one write per user per minute when nothing changed

_seen: dict[int, tuple[str, float]] = {}
_lock = threading.Lock()


def ensure(user_id: int, timezone: str) -> None:
    now = time.monotonic()
    with _lock:
        known = _seen.get(user_id)
        if known is not None and known[0] == timezone and now - known[1] < REFRESH_SECONDS:
            return
    conn = db.get_connection()
    try:
        with conn:
            row = conn.execute("SELECT timezone FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                conn.execute(  # OR IGNORE: parallel first requests both insert
                    "INSERT OR IGNORE INTO users (id, username, password_hash, timezone)"
                    " VALUES (?, ?, '', ?)",
                    (user_id, f"user-{user_id}", timezone),
                )
    finally:
        conn.close()
    if row is not None and row["timezone"] != timezone:
        try:
            db.set_user_timezone(user_id, timezone)
        except db.InvalidInput:
            pass  # auth validates timezones; an unknown one keeps the old value
    with _lock:
        _seen[user_id] = (timezone, now)


def forget_cache() -> None:
    """Drop what this process remembers (tests switch databases)."""
    with _lock:
        _seen.clear()
