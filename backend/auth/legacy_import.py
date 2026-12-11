"""Copy users and sessions from a chat database made before the auth service.

Used once, on the auth service's first start (AUTH_IMPORT_FROM names chat's
database file), and by scripts/migrate_auth.py. It only reads chat's file and
runs only while the auth database has no users, so it can never overwrite
accounts. Blanking chat's old password hashes stays a deliberate step
(scripts/migrate_auth.py).
"""

from __future__ import annotations

import logging
import os
import time

from backend import sqlcipher
from backend.auth import store

logger = logging.getLogger(__name__)


def _has_table(conn, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


def import_from_chat_db(chat_db_path: str) -> int:
    """Copy users with a password hash (ids kept) and their live sessions.

    Returns how many users were copied: 0 when the auth database already has
    users, or chat's file is missing or holds no passwords."""
    if not chat_db_path or not os.path.exists(chat_db_path):
        return 0
    auth = store.get_connection()
    try:
        if auth.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None:
            return 0
        chat = sqlcipher.connect(chat_db_path)
        try:
            users = chat.execute(
                "SELECT id, username, password_hash, timezone, created_at FROM users"
                " WHERE password_hash != ''"
            ).fetchall()
            sessions = chat.execute(
                "SELECT token_hash, user_id, created_at, expires_at FROM sessions"
                " WHERE expires_at > ?", (int(time.time()),)
            ).fetchall() if _has_table(chat, "sessions") else []
        finally:
            chat.close()
        copied = {row["id"] for row in users}
        with auth:
            auth.executemany(
                "INSERT INTO users (id, username, password_hash, timezone, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [tuple(row) for row in users],
            )
            auth.executemany(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at)"
                " VALUES (?, ?, ?, ?)",
                [tuple(row) for row in sessions if row["user_id"] in copied],
            )
    finally:
        auth.close()
    if users:
        logger.info("Imported users=%d sessions=%d from the chat database",
                    len(users), len(sessions))
    return len(users)
