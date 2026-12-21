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
                        (row["record_id"], "npr" if row["unit"] == "money" else row["unit"],
                         row["amount_x100"]))
                    counts["amounts"] += 1
            _bump_sequence(target, "journal_entries")
            _bump_sequence(target, "tracker_records")
            target.execute("INSERT INTO migrations (name, done_at) VALUES (?, ?)",
                           (MARK, int(time.time())))
    finally:
        source.close()
        target.close()
    return counts


ITEMS_MARK = "chat_items_v1"


def migrate_items(chat_path: str, records_path: str) -> dict:
    """Copy chat's notes, memories and tasks into records, keeping ids (plan 2b):
    items with their vectors and embedding jobs, tasks with their reminders,
    push subscriptions, the retry rows of item and task writes (turn keys
    included) and the lasting Undo cards. Its own mark: runs once, also after
    the journal batch. Reminder leases are cleared, so a reminder chat had
    claimed is sent once by records; a sent one stays sent."""
    from backend.records import items

    store.DB_PATH = records_path
    store.init_db()
    source = sqlcipher.connect(chat_path)
    target = sqlcipher.connect(records_path)
    counts = {name: 0 for name in ("items", "vectors", "embedding_jobs", "tasks", "reminders",
                                   "push_subscriptions", "retry_rows", "reply_changes")}

    def copy(name: str, rows, sql: str, values) -> None:
        for row in rows:
            target.execute(sql, values(row))
            counts[name] += 1

    try:
        with target:
            target.execute("BEGIN IMMEDIATE")
            target.execute("""CREATE TABLE IF NOT EXISTS migrations (
                                  name TEXT PRIMARY KEY, done_at INTEGER NOT NULL)""")
            if target.execute("SELECT 1 FROM migrations WHERE name = ?",
                              (ITEMS_MARK,)).fetchone():
                raise AlreadyDone
            if _has_table(source, "items"):
                copy("items", source.execute(
                    """SELECT id, user_id, kind, title, content, created_at FROM items
                        WHERE kind IN ('note', 'memory') ORDER BY id"""),
                    """INSERT INTO items (id, user_id, kind, title, content, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    lambda r: (r["id"], r["user_id"], r["kind"], r["title"], r["content"],
                               r["created_at"]))
            if _has_table(source, "item_vectors"):
                copy("vectors", source.execute(
                    """SELECT v.* FROM item_vectors AS v JOIN items AS t ON t.id = v.item_id
                        WHERE t.kind IN ('note', 'memory')"""),
                    """INSERT INTO item_vectors (item_id, model, dimensions, content_hash, vector)
                       VALUES (?, ?, ?, ?, ?)""",
                    lambda r: (r["item_id"], r["model"], r["dimensions"], r["content_hash"],
                               r["vector"]))
            if _has_table(source, "item_embedding_jobs"):
                copy("embedding_jobs", source.execute(
                    """SELECT j.* FROM item_embedding_jobs AS j JOIN items AS t ON t.id = j.item_id
                        WHERE t.kind IN ('note', 'memory')"""),
                    """INSERT OR REPLACE INTO item_embedding_jobs
                           (item_id, user_id, attempts, next_attempt_at, last_error,
                            lease_owner, lease_until)
                       VALUES (?, ?, ?, ?, ?, NULL, 0)""",
                    lambda r: (r["item_id"], r["user_id"], r["attempts"], r["next_attempt_at"],
                               r["last_error"]))
            if _has_table(source, "tasks"):
                copy("tasks", source.execute("SELECT * FROM tasks ORDER BY id"),
                     """INSERT INTO tasks (id, user_id, title, due_at_utc, timezone, due_date,
                            completed, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                     lambda r: (r["id"], r["user_id"], r["title"], r["due_at_utc"],
                                r["timezone"], r["due_date"], r["completed"], r["created_at"]))
            if _has_table(source, "task_reminders"):
                copy("reminders", source.execute("SELECT * FROM task_reminders"),
                     """INSERT INTO task_reminders (task_id, user_id, scheduled_at, status,
                            attempts, next_attempt_at, lease_owner, lease_until, last_error,
                            sent_at) VALUES (?, ?, ?, ?, ?, ?, NULL, 0, ?, ?)""",
                     lambda r: (r["task_id"], r["user_id"], r["scheduled_at"],
                                "pending" if r["status"] == "sending" else r["status"],
                                r["attempts"], r["next_attempt_at"], r["last_error"],
                                r["sent_at"]))
            if _has_table(source, "push_subscriptions"):
                copy("push_subscriptions", source.execute(
                    "SELECT * FROM push_subscriptions ORDER BY id"),
                    """INSERT INTO push_subscriptions (id, user_id, endpoint, p256dh, auth,
                           created_at) VALUES (?, ?, ?, ?, ?, ?)""",
                    lambda r: (r["id"], r["user_id"], r["endpoint"], r["p256dh"], r["auth"],
                               r["created_at"]))
            if _has_table(source, "api_idempotency"):
                marks = ",".join("?" for _ in items.ITEM_OPERATIONS)
                copy("retry_rows", source.execute(
                    f"""SELECT * FROM api_idempotency WHERE status = 'completed'
                          AND operation IN ({marks})""", items.ITEM_OPERATIONS),
                    """INSERT INTO api_idempotency (user_id, idempotency_key, operation,
                           payload_hash, status, response_json, lease_until, created_at,
                           updated_at) VALUES (?, ?, ?, ?, 'completed', ?, 0, ?, ?)""",
                    lambda r: (r["user_id"], r["idempotency_key"], r["operation"],
                               r["payload_hash"], r["response_json"], r["created_at"],
                               r["updated_at"]))
            if _has_table(source, "reply_changes"):
                copy("reply_changes", source.execute(
                    "SELECT * FROM reply_changes ORDER BY change_id"),
                    """INSERT INTO reply_changes (change_id, user_id, conversation_id,
                           message_id, kind, item_id, card_json) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    lambda r: (r["change_id"], r["user_id"], r["conversation_id"],
                               r["message_id"], r["kind"], r["item_id"], r["card_json"]))
            for table in ("items", "tasks", "push_subscriptions"):
                _bump_sequence(target, table)
            target.execute("INSERT INTO migrations (name, done_at) VALUES (?, ?)",
                           (ITEMS_MARK, int(time.time())))
    finally:
        source.close()
        target.close()
    return counts


def import_from_chat_db(chat_path: str) -> dict | None:
    """On start: copy from chat's file, each batch once; None if both were done."""
    if not chat_path or not os.path.exists(chat_path):
        return None
    done = {}
    for name, batch in (("journal", migrate), ("items", migrate_items)):
        try:
            counts = batch(chat_path, store.DB_PATH)
        except AlreadyDone:
            continue
        logger.info("Copied %s from chat: %s", name,
                    " ".join(f"{key}={count}" for key, count in counts.items()))
        done.update(counts)
    return done or None
