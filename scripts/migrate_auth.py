"""Move users and sessions from the chat database into the auth service's.

Run once, with both services stopped, when deploying the auth service:

    uv run python scripts/migrate_auth.py --chat-db /data/app.db --auth-db /data/auth.db

It copies every user (id, username, password hash, timezone) and every live
session into the auth database in one transaction. Then, in a second one, it
blanks chat's copies: chat keeps a row per user id (its tables point at it),
with username "user-<id>" and no password, and no sessions. It refuses to run
when the auth database already has users, except to finish the second step if
a run stopped between the two.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import sqlcipher  # noqa: E402
from backend.auth import store  # noqa: E402


def _has_sessions(chat) -> bool:
    """A chat database made after the auth service has no sessions table."""
    return chat.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sessions'"
    ).fetchone() is not None


def _blank_chat_copies(chat) -> None:
    with chat:
        chat.execute("UPDATE users SET username = 'user-' || id, password_hash = ''")
        if _has_sessions(chat):
            chat.execute("DELETE FROM sessions")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chat-db", required=True)
    parser.add_argument("--auth-db", required=True)
    args = parser.parse_args(argv)

    store.DB_PATH = args.auth_db
    store.init_db()
    chat = sqlcipher.connect(args.chat_db)
    auth = store.get_connection()
    try:
        users = chat.execute(
            "SELECT id, username, password_hash, timezone, created_at FROM users"
        ).fetchall()
        existing = {row["id"] for row in auth.execute("SELECT id FROM users")}
        if existing:
            unfinished = chat.execute(
                "SELECT count(*) FROM users WHERE password_hash != ''").fetchone()[0]
            if unfinished and existing == {row["id"] for row in users}:
                _blank_chat_copies(chat)
                print(f"Finished an earlier run: blanked {len(users)} users in chat.")
                return
            raise SystemExit("The auth database already has users; refusing to migrate twice.")

        sessions = chat.execute(
            "SELECT token_hash, user_id, created_at, expires_at FROM sessions"
            " WHERE expires_at > ?", (int(time.time()),)
        ).fetchall() if _has_sessions(chat) else []
        with auth:
            auth.executemany(
                "INSERT INTO users (id, username, password_hash, timezone, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [tuple(row) for row in users],
            )
            auth.executemany(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at)"
                " VALUES (?, ?, ?, ?)",
                [tuple(row) for row in sessions],
            )
        _blank_chat_copies(chat)
        print(f"Moved {len(users)} users and {len(sessions)} live sessions to auth.")
    finally:
        auth.close()
        chat.close()


if __name__ == "__main__":
    main()
