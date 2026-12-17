"""The records database: only the records service opens it."""

from __future__ import annotations

import json
import os
import time

from backend import sqlcipher

DB_PATH = os.getenv("RECORDS_DB_PATH", "records.db")


class InvalidInput(ValueError):
    """Bad input, with a message the user can read (INVALID_ARGUMENT)."""


def normalised(clean: dict, given: dict) -> dict:
    """`clean` if `given` already held exactly those values; a create takes
    only fields that went through Normalize (records normalises again and
    compares)."""
    if any(given.get(name) != value for name, value in clean.items()):
        raise InvalidInput("These fields are not normalised. Normalize them first.")
    return clean


class StaleVersion(Exception):
    """The record changed since its version was read (FAILED_PRECONDITION)."""


class NotFound(Exception):
    """No such record for this user (NOT_FOUND)."""


def get_connection():
    return sqlcipher.connect(DB_PATH)


def read(work):
    conn = get_connection()
    try:
        return work(conn)
    finally:
        conn.close()


def write(user_id: int, key: str, work) -> dict:
    """Run `work(conn)` in one write transaction, once per (user, key): a retry
    returns the first answer. The answer is stored in the same transaction."""
    key = (key or "").strip()
    if not key or len(key) > 128:
        raise InvalidInput("Idempotency key must contain 1 to 128 characters.")
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT response_json FROM idempotency_keys WHERE user_id = ? AND key = ?",
                (user_id, key)).fetchone()
            if row is not None:
                return json.loads(row["response_json"])
            answer = work(conn)
            conn.execute(
                """INSERT INTO idempotency_keys (user_id, key, response_json, created_at)
                   VALUES (?, ?, ?, ?)""",
                (user_id, key, json.dumps(answer), int(time.time())))
            return answer
    finally:
        conn.close()


def add_source_column(conn, table: str) -> None:
    """A hash of the message a record was saved from (Regenerate asks for it):
    older files gain the column, empty for rows saved before."""
    columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if "source_hash" not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN source_hash TEXT NOT NULL DEFAULT ''")


def saved_from(user_id: int, table: str, conversation_id: int, source_hash: str) -> list[int]:
    """Ids in `table` (journal_entries or books) saved from one message of a chat."""
    if not source_hash:
        return []
    return read(lambda conn: [row[0] for row in conn.execute(
        f"""SELECT id FROM {table} WHERE user_id = ? AND conversation_id = ?
               AND source_hash = ? ORDER BY id""",
        (user_id, conversation_id, source_hash))])


def init_db() -> None:
    from backend.records import books, items, journal, news, tasks, trackers, turn_creates

    conn = get_connection()
    try:
        with conn:
            # A retried write returns its first answer (same user and key).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    user_id       INTEGER NOT NULL,
                    key           TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at    INTEGER NOT NULL,
                    PRIMARY KEY (user_id, key)
                )
            """)
            journal.create_tables(conn)
            trackers.create_tables(conn)
            books.create_tables(conn)
            turn_creates.create_tables(conn)
            items.create_tables(conn)
            tasks.create_tables(conn)
            news.create_tables(conn)
            purge_old_answers(conn)
    finally:
        conn.close()


# A retry comes within minutes; a week-old answer is never reused (chat kept
# the same limit before notes, memories and tasks moved here).
ANSWER_TTL_SECONDS = 7 * 24 * 3600


def purge_old_answers(conn, now: int | None = None) -> None:
    """Drop stored retry answers older than a week (at startup)."""
    cutoff = int(now if now is not None else time.time()) - ANSWER_TTL_SECONDS
    conn.execute("DELETE FROM idempotency_keys WHERE created_at < ?", (cutoff,))
    conn.execute("DELETE FROM api_idempotency WHERE updated_at < ?", (cutoff,))
