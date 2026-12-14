"""Records' one-time copy of chat's journal entries (with their vectors) and
tracker records, keeping their ids (D7).

Runs in one records transaction and marks the records database, so it runs
once: `import_from_chat_db` (on start, RECORDS_IMPORT_FROM) skips a marked
database, `migrate` raises AlreadyDone. Chat's file is only read; its tables
are dropped one release later. Logs counts only, never content.
"""

from __future__ import annotations

import calendar
import logging
import os
import time

from backend import sqlcipher
from backend.records import store

logger = logging.getLogger(__name__)

MARK = "from_chat_v1"


class AlreadyDone(Exception):
    """The records database was already filled from chat."""


def _epoch(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    try:
        return calendar.timegm(time.strptime(str(value)[:19], "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return int(time.time())


def _has_table(conn, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                        (name,)).fetchone() is not None


def _bump_sequence(conn, table: str) -> None:
    """Keep AUTOINCREMENT past every copied id, so ids are never reused."""
    top = conn.execute(f"SELECT MAX(rowid) FROM {table}").fetchone()[0] or 0
    if conn.execute("UPDATE sqlite_sequence SET seq = MAX(seq, ?) WHERE name = ?",
                    (top, table)).rowcount == 0 and top:
        conn.execute("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", (table, top))


def migrate(chat_path: str, records_path: str) -> dict:
    """Copy everything from chat's file into the records file at `records_path`."""
    store.DB_PATH = records_path
    store.init_db()
    source = sqlcipher.connect(chat_path)
    target = sqlcipher.connect(records_path)
    counts = {"journal": 0, "vectors": 0, "trackers": 0, "amounts": 0}
    try:
        with target:
            target.execute("BEGIN IMMEDIATE")
            target.execute("""CREATE TABLE IF NOT EXISTS migrations (
                                  name TEXT PRIMARY KEY, done_at INTEGER NOT NULL)""")
            if target.execute("SELECT 1 FROM migrations WHERE name = ?", (MARK,)).fetchone():
                raise AlreadyDone
            if _has_table(source, "journal_details"):
                for row in source.execute(
                        """SELECT t.id, t.user_id, t.title, t.content, t.created_at,
                                  d.event_date, d.category, d.tags
                             FROM items AS t JOIN journal_details AS d ON d.item_id = t.id
                            WHERE t.kind = 'journal' ORDER BY t.id"""):
                    target.execute(
                        """INSERT INTO journal_entries (id, user_id, title, content, event_date,
                               category, tags, conversation_id, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)""",
                        (row["id"], row["user_id"], row["title"], row["content"],
                         row["event_date"], row["category"], row["tags"],
                         _epoch(row["created_at"])))
                    counts["journal"] += 1
                for row in source.execute(
                        """SELECT v.item_id, v.content_hash, v.model, v.dimensions, v.vector
                             FROM item_vectors AS v JOIN items AS t ON t.id = v.item_id
                            WHERE t.kind = 'journal'"""):
                    target.execute(
                        """INSERT INTO journal_vectors (entry_id, content_hash, model,
                               dimensions, vector) VALUES (?, ?, ?, ?, ?)""",
                        (row["item_id"], row["content_hash"], row["model"],
                         row["dimensions"], row["vector"]))
                    counts["vectors"] += 1
            if _has_table(source, "tracker_records"):
                for row in source.execute("SELECT * FROM tracker_records ORDER BY record_id"):
                    target.execute(
                        """INSERT INTO tracker_records (record_id, user_id, category, event_date,
                               note, conversation_id, source_hash, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (row["record_id"], row["user_id"], row["category"], row["event_date"],
                         row["note"], row["conversation_id"], row["source_hash"],
                         row["created_at"]))
                    counts["trackers"] += 1
                for row in source.execute("SELECT * FROM tracker_amounts"):
                    target.execute(
                        """INSERT INTO tracker_amounts (record_id, unit, amount_x100)
                           VALUES (?, ?, ?)""",
                        (row["record_id"], row["unit"], row["amount_x100"]))
                    counts["amounts"] += 1
            _bump_sequence(target, "journal_entries")
            _bump_sequence(target, "tracker_records")
            target.execute("INSERT INTO migrations (name, done_at) VALUES (?, ?)",
                           (MARK, int(time.time())))
    finally:
        source.close()
        target.close()
    return counts


def import_from_chat_db(chat_path: str) -> dict | None:
    """On start: copy from chat's file once; None if there is nothing to do."""
    if not chat_path or not os.path.exists(chat_path):
        return None
    try:
        counts = migrate(chat_path, store.DB_PATH)
    except AlreadyDone:
        return None
    logger.info("Copied records from chat: %s",
                " ".join(f"{name}={count}" for name, count in counts.items()))
    return counts
