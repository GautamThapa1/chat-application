"""SQLite persistence for accounts and user-owned application data."""

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import tempfile
import time
from datetime import (
    date,
    datetime,
    time as datetime_time,
    timedelta,
    timezone as dt_timezone,
)
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import sqlcipher3
from dotenv import load_dotenv

from backend.embeddings import (
    embedding_model,
    note_content_hash,
    validate_embedding_vector,
)
from backend.service import search_text

logger = logging.getLogger(__name__)


# DB_PATH lets Docker keep the database on a mounted volume (e.g. /data/app.db).
DB_PATH = os.getenv("DB_PATH", "app.db")
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _database_key() -> str:
    load_dotenv(ENV_PATH)
    key = os.getenv("DATABASE_KEY")
    if not key:
        raise RuntimeError("Set DATABASE_KEY before opening the database.")
    return key


def _apply_database_key(conn, key: str) -> None:
    # Apply the SQLCipher encryption key and verify 
    # it by attempting to read the database schema.
    escaped_key = key.replace("'", "''")
    conn.execute(f"PRAGMA key = '{escaped_key}'")
    conn.execute("SELECT count(*) FROM sqlite_master").fetchone()


def _is_plaintext_database(path: str) -> bool:
    # Check whether the database is a plaintext SQLite file.
    # so we know if we are migrating encrypted or unencrypted database
    try:
        with open(path, "rb") as database_file:
            return database_file.read(16) == b"SQLite format 3\x00"
    except FileNotFoundError:
        return False


def _migrate_plaintext_database(path: str, key: str) -> None:
    # use a temporary database to migrate our old database to newer one
    path_obj = Path(path)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{path_obj.name}.",
        suffix=".encrypted",
        dir=path_obj.parent,
    )
    os.close(descriptor)
    try:
        conn = sqlcipher3.connect(temporary_path)
        try:
            _apply_database_key(conn, key)
            conn.execute(
                "ATTACH DATABASE ? AS plaintext KEY ''",
                (str(path_obj.resolve()),),
            )
            conn.execute("SELECT sqlcipher_export('main', 'plaintext')").fetchone()
            conn.execute("DETACH DATABASE plaintext")
        finally:
            conn.close()

        conn = sqlcipher3.connect(temporary_path)
        try:
            _apply_database_key(conn, key)
        finally:
            conn.close()

        source = sqlite3.connect(path)
        try:
            checkpoint = source.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
            if checkpoint and checkpoint[0] != 0:
                raise RuntimeError("Could not safely checkpoint the database.")
        finally:
            source.close()

        for suffix in ("-wal", "-shm"):
            try:
                os.unlink(str(path_obj) + suffix)
            except FileNotFoundError:
                pass
        os.replace(temporary_path, path)
    finally:
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                os.unlink(temporary_path + suffix)
            except FileNotFoundError:
                pass


# SQLCipher spends about 100 ms turning the passphrase into a key on every
# open. The result depends only on the passphrase and the file's salt, so derive
# it once and open with the raw key afterwards (SQLCipher 4 default settings).
_KDF_ITERATIONS = 256_000
_raw_keys: dict[tuple[str, bytes], str] = {}


def _raw_database_key(passphrase: str, path: str) -> str | None:
    try:
        with open(path, "rb") as database_file:
            salt = database_file.read(16)
    except OSError:
        return None
    if len(salt) < 16:
        return None
    cache_key = (hashlib.sha256(passphrase.encode()).hexdigest(), salt)
    if cache_key not in _raw_keys:
        derived = hashlib.pbkdf2_hmac(
            "sha512", passphrase.encode(), salt, _KDF_ITERATIONS, 32
        )
        _raw_keys[cache_key] = f"x'{derived.hex()}{salt.hex()}'"
    return _raw_keys[cache_key]


def _open_with_key(key: str):
    conn = sqlcipher3.connect(DB_PATH)
    try:
        _apply_database_key(conn, key)
    except sqlcipher3.DatabaseError:
        conn.close()
        raise
    return conn


def get_connection():
    key = _database_key()
    if _is_plaintext_database(DB_PATH):
        _migrate_plaintext_database(DB_PATH, key)

    conn = None
    raw_key = _raw_database_key(key, DB_PATH)
    if raw_key is not None:
        try:
            conn = _open_with_key(raw_key)
        except sqlcipher3.DatabaseError:
            pass  # not a default-format database: let SQLCipher derive the key
    if conn is None:
        try:
            conn = _open_with_key(key)
        except sqlcipher3.DatabaseError as exc:
            raise RuntimeError(
                "Could not open the database with DATABASE_KEY; check the key "
                "or database integrity."
            ) from exc

    conn.row_factory = sqlcipher3.Row
    conn.execute("PRAGMA foreign_keys = ON") # don't allow invalid user and CASCADE on delete functionality
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def _table_exists(conn, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone() is not None


def _table_columns(conn, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def _preserve_unowned_table(conn, table: str, ownership_columns: set[str]) -> None:
    if not _table_exists(conn, table):
        return
    if ownership_columns.issubset(_table_columns(conn, table)):
        return

    legacy_table = f"legacy_{table}"
    if _table_exists(conn, legacy_table):
        raise RuntimeError(
            f"Cannot migrate {table}: {legacy_table} already exists. "
            "Resolve the existing legacy table before retrying."
        )
    logger.info("Migrating table %s: keeping the old one as %s", table, legacy_table)
    conn.execute(f'ALTER TABLE "{table}" RENAME TO "{legacy_table}"')




_ITEMS_TABLE = """
    CREATE TABLE IF NOT EXISTS {name} (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        kind       TEXT NOT NULL CHECK (kind IN ('note', 'memory', 'journal')),
        title      TEXT NOT NULL,
        content    TEXT NOT NULL,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
"""


def _allow_journal_items(conn) -> None:
    """Rebuild an `items` table made before journals: its CHECK cannot be altered.

    Foreign keys are off during the swap, so dropping the old table does not
    cascade to vectors and jobs; rows, ids and the id counter are kept.
    """
    def outdated() -> bool:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'items'"
        ).fetchone()
        return row is not None and "'journal'" not in row[0]

    if not outdated():
        return
    conn.execute("PRAGMA foreign_keys = OFF")  # no effect inside a transaction
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if not outdated():  # another process got here first
                return
            seq = conn.execute(
                "SELECT seq FROM sqlite_sequence WHERE name = 'items'"
            ).fetchone()
            logger.info("Migrating table items: adding journal entries (rows kept)")
            conn.execute(_ITEMS_TABLE.format(name="items_new"))
            conn.execute(
                """INSERT INTO items_new (id, user_id, kind, title, content, created_at)
                   SELECT id, user_id, kind, title, content, created_at FROM items"""
            )
            conn.execute("DROP TABLE items")
            conn.execute("ALTER TABLE items_new RENAME TO items")
            if seq is not None:
                conn.execute("DELETE FROM sqlite_sequence WHERE name = 'items'")
                conn.execute(
                    "INSERT INTO sqlite_sequence (name, seq) VALUES ('items', ?)",
                    (seq[0],),
                )
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def init_db():
    conn = get_connection()
    try:
        _allow_journal_items(conn)
        conn.execute("BEGIN IMMEDIATE")
        with conn:
            # Idempotency records survive crashes and provide the original
            # response for retries. The processing lease lets a crashed owner
            # be recovered without allowing concurrent owners to mutate twice.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS api_idempotency (
                    user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    idempotency_key TEXT NOT NULL,
                    operation     TEXT NOT NULL,
                    payload_hash  TEXT NOT NULL,
                    status        TEXT NOT NULL CHECK (
                        status IN ('processing', 'completed')
                    ),
                    response_json TEXT,
                    lease_until   INTEGER NOT NULL DEFAULT 0,
                    created_at    INTEGER NOT NULL,
                    updated_at    INTEGER NOT NULL,
                    PRIMARY KEY (user_id, idempotency_key)
                )
            """)
            # Conversation responses use this small marker table to make
            # WebSocket retries idempotent without adding hidden chat messages.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_response_requests (
                    conversation_id INTEGER NOT NULL,
                    user_id         INTEGER NOT NULL,
                    request_id      TEXT NOT NULL,
                    PRIMARY KEY (conversation_id, user_id, request_id),
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id)
                        ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    timezone      TEXT NOT NULL DEFAULT 'UTC',
                    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            if "timezone" not in _table_columns(conn, "users"):
                conn.execute(
                    "ALTER TABLE users ADD COLUMN timezone TEXT NOT NULL DEFAULT 'UTC'"
                )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL
                )
            """)

            _preserve_unowned_table(conn, "messages", {"user_id", "conversation_id"})
            _preserve_unowned_table(conn, "notes", {"user_id"})
            _preserve_unowned_table(conn, "tasks", {"user_id"})

            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title           TEXT NOT NULL,
                    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (conversation_id, user_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    message_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content         TEXT NOT NULL,
                    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE
                )
            """)
            # A delete-all request waiting for the user's typed confirmation.
            # `scope` narrows it (a tracker category); the token carries it, so
            # the confirming call cannot widen what is deleted. An older table
            # lacks both: SQLite cannot alter its CHECK, so it is rebuilt.
            found = conn.execute(
                """SELECT sql FROM sqlite_master
                    WHERE type = 'table' AND name = 'pending_confirmations'"""
            ).fetchone()
            rebuild_confirmations = found is not None and "delete_memory" not in found[0]
            old_has_scope = rebuild_confirmations and "scope" in _table_columns(
                conn, "pending_confirmations")
            if rebuild_confirmations:
                logger.info("Migrating table pending_confirmations: new delete cards (rows kept)")
                conn.execute(
                    "ALTER TABLE pending_confirmations RENAME TO pending_confirmations_old")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pending_confirmations (
                    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    conversation_id INTEGER NOT NULL,
                    action          TEXT NOT NULL
                        CHECK (action IN ('clear_notes', 'clear_tasks', 'clear_trackers',
                                          'clear_memories', 'clear_journal',
                                          'delete_note', 'delete_task', 'delete_memory')),
                    token_hash      TEXT NOT NULL,
                    expires_at      INTEGER NOT NULL,
                    scope           TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (user_id, conversation_id, action, scope),
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id)
                        ON DELETE CASCADE
                )
            """)
            if rebuild_confirmations:
                kept = "user_id, conversation_id, action, token_hash, expires_at" + (
                    ", scope" if old_has_scope else "")
                conn.execute(
                    f"""INSERT INTO pending_confirmations ({kept})
                        SELECT {kept} FROM pending_confirmations_old""")
                conn.execute("DROP TABLE pending_confirmations_old")
            # 'draft' marks a request that Stop claimed before its reply finished.
            request_columns = {
                row["name"] for row in conn.execute(
                    "PRAGMA table_info(conversation_response_requests)"
                ).fetchall()
            }
            if "kind" not in request_columns:
                conn.execute(
                    """ALTER TABLE conversation_response_requests
                       ADD COLUMN kind TEXT NOT NULL DEFAULT 'reply'"""
                )
            # The user message a Stop saved, so a resend of the same prompt
            # can find the turn it repeats (create_anchor). NULL before.
            if "user_message_id" not in request_columns:
                conn.execute(
                    """ALTER TABLE conversation_response_requests
                       ADD COLUMN user_message_id INTEGER"""
                )
            # Partial replies of stopped edits and regenerations. Kept out of
            # `messages`, so history, search, indexing and the model never see them.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS stopped_drafts (
                    draft_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id   INTEGER NOT NULL,
                    user_id           INTEGER NOT NULL,
                    mode              TEXT NOT NULL CHECK (mode IN ('edit', 'regenerate')),
                    target_message_id INTEGER NOT NULL UNIQUE
                        REFERENCES messages(message_id) ON DELETE CASCADE,
                    prompt            TEXT NOT NULL,
                    content           TEXT NOT NULL,
                    created_at        TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id)
                        ON DELETE CASCADE
                )
            """)
            # Which message a turn's create keys belong to (see turn_seed).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS turn_seeds (
                    user_id         INTEGER NOT NULL,
                    conversation_id INTEGER NOT NULL,
                    anchor          INTEGER NOT NULL,
                    seed            TEXT NOT NULL,
                    create_anchor   INTEGER,
                    PRIMARY KEY (user_id, conversation_id, anchor),
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id)
                        ON DELETE CASCADE
                )
            """)
            # A resent stopped turn keys its creates on the stopped turn's anchor.
            seed_columns = {
                row["name"] for row in conn.execute(
                    "PRAGMA table_info(turn_seeds)").fetchall()
            }
            if "create_anchor" not in seed_columns:
                conn.execute("ALTER TABLE turn_seeds ADD COLUMN create_anchor INTEGER")
            # LangGraph checkpoints (AGENT_CHECKPOINTS=1): the agent's state for
            # each conversation's latest turn. Not a source of truth; messages
            # are. Deleting the conversation or user deletes them.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_checkpoints (
                    thread_id            TEXT NOT NULL,
                    checkpoint_ns        TEXT NOT NULL DEFAULT '',
                    checkpoint_id        TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    user_id              INTEGER NOT NULL
                        REFERENCES users(id) ON DELETE CASCADE,
                    conversation_id      INTEGER NOT NULL
                        REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    checkpoint_type      TEXT NOT NULL,
                    checkpoint           BLOB NOT NULL,
                    metadata_type        TEXT NOT NULL,
                    metadata             BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_checkpoint_writes (
                    thread_id     TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id       TEXT NOT NULL,
                    idx           INTEGER NOT NULL,
                    channel       TEXT NOT NULL,
                    value_type    TEXT NOT NULL,
                    value         BLOB NOT NULL,
                    task_path     TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )
            """)
            # LangGraph may save a step's writes before its checkpoint row, so
            # writes have no foreign key; this trigger (which also fires on
            # cascading deletes) removes them with their checkpoint.
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS agent_checkpoint_writes_cleanup
                AFTER DELETE ON agent_checkpoints
                BEGIN
                    DELETE FROM agent_checkpoint_writes
                     WHERE thread_id = OLD.thread_id
                       AND checkpoint_ns = OLD.checkpoint_ns
                       AND checkpoint_id = OLD.checkpoint_id;
                END
            """)
            # Chat messages are no longer embedded (search is by title only).
            conn.execute("DROP TABLE IF EXISTS conversation_embedding_index")
            conn.execute("DROP TABLE IF EXISTS conversation_embedding_jobs")
            # Notes, memories and journal entries share one table, told apart
            # by `kind`.
            conn.execute(_ITEMS_TABLE.format(name="items"))
            # Replaced by item_vectors; vectors are re-made from the items.
            conn.execute("DROP TABLE IF EXISTS item_embedding_index")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS item_vectors (
                    item_id       INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
                    model         TEXT NOT NULL,
                    dimensions    INTEGER NOT NULL CHECK (dimensions > 0),
                    content_hash  TEXT NOT NULL,
                    vector        BLOB NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS item_embedding_jobs (
                    item_id         INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
                    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    attempts        INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at INTEGER NOT NULL DEFAULT 0,
                    last_error      TEXT,
                    lease_owner     TEXT,
                    lease_until     INTEGER NOT NULL DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS item_embedding_dedupe (
                    item_id       INTEGER NOT NULL,
                    content_hash  TEXT NOT NULL,
                    model         TEXT NOT NULL,
                    PRIMARY KEY (item_id, content_hash, model),
                    FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title      TEXT NOT NULL,
                    due_at_utc INTEGER,
                    timezone   TEXT NOT NULL DEFAULT 'UTC',
                    due_date   TEXT,
                    completed  INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            task_columns = _table_columns(conn, "tasks")
            if "due_at_utc" not in task_columns:
                conn.execute("ALTER TABLE tasks ADD COLUMN due_at_utc INTEGER")
            if "timezone" not in task_columns:
                conn.execute(
                    "ALTER TABLE tasks ADD COLUMN timezone TEXT NOT NULL DEFAULT 'UTC'"
                )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_reminders (
                    task_id         INTEGER PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
                    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    scheduled_at    INTEGER NOT NULL,
                    status          TEXT NOT NULL DEFAULT 'pending'
                                    CHECK (status IN ('pending', 'sending', 'sent', 'expired', 'cancelled')),
                    attempts        INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at INTEGER NOT NULL DEFAULT 0,
                    lease_owner     TEXT,
                    lease_until     INTEGER NOT NULL DEFAULT 0,
                    last_error      TEXT,
                    sent_at         INTEGER
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS push_subscriptions (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    endpoint   TEXT NOT NULL UNIQUE,
                    p256dh     TEXT NOT NULL,
                    auth       TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_task_reminders_due "
                "ON task_reminders(status, next_attempt_at, scheduled_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_push_subscriptions_user "
                "ON push_subscriptions(user_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_user_updated "
                "ON conversations(user_id, updated_at DESC, conversation_id DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_conversation "
                "ON messages(user_id, conversation_id, message_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_items_user_kind "
                "ON items(user_id, kind, id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_item_embedding_jobs_due "
                "ON item_embedding_jobs(next_attempt_at, item_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_user_status "
                "ON tasks(user_id, completed, id)"
            )
            # The Undo cards of what a saved reply changed: each row is the
            # browser's tool_result ({"tool", "result"}) as streamed. A write
            # that changes or deletes the item drops its row
            # (drop_reply_changes), so a card never writes back stale values.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS reply_changes (
                    change_id       INTEGER PRIMARY KEY,
                    user_id         INTEGER NOT NULL,
                    conversation_id INTEGER NOT NULL,
                    message_id      INTEGER NOT NULL
                        REFERENCES messages(message_id) ON DELETE CASCADE,
                    kind            TEXT NOT NULL CHECK (kind IN ('note','memory','task')),
                    item_id         INTEGER NOT NULL,
                    card_json       TEXT NOT NULL
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reply_changes_item "
                "ON reply_changes(user_id, kind, item_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reply_changes_message "
                "ON reply_changes(message_id)"
            )
            from backend.service import attachments, journal, text_items, trackers

            attachments.create_tables(conn)
            journal.create_tables(conn)
            trackers.create_tables(conn)
            # One row per web search attempt, for the daily and monthly caps.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS web_searches (
                    search_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at INTEGER NOT NULL
                )
            """)
            _purge_expired(conn)
            text_items.reconcile_jobs(conn)
    finally:
        conn.close()


MAX_MESSAGE_CHARS = 10_000
MAX_REQUEST_ID_CHARS = 64


class StaleVersion(Exception):
    """The item changed since the user read it; the message is for the user."""


# An Undo found its item no longer as its card left it (`expected`).
CHANGED_SINCE = "It was changed since, so it was not undone."


def check_expected(operation: str, expected: dict | None, current: dict) -> None:
    """Refuse an Undo (StaleVersion) whose item no longer holds what the
    change wrote: `expected` is the card's `undo.after`. A done task is
    refused too. None (a sidebar edit) checks nothing: the last write wins.
    Call it inside the write transaction, before writing."""
    if expected is None:
        return
    blank = {field: expected.get(field) or "" for field in expected}
    now = {field: current.get(field) or "" for field in current}
    if not _unchanged_since(operation, blank, now):
        raise StaleVersion(CHANGED_SINCE)


class InvalidInput(ValueError):
    """Bad input, with a message written for the user.

    The service shows this message to the browser. Any other ValueError may
    carry internal detail, so it is logged and replaced with a generic message.
    """


# --------------------------------------------------------------------------- #
# Conversations and messages
# --------------------------------------------------------------------------- #
class ConversationNotFound(LookupError):
    """Raised when a conversation is missing or belongs to another user."""


def create_conversation(user_id: int, title: str = "New chat") -> dict:
    conn = get_connection()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
                (user_id, title.strip()[:120] or "New chat"),
            )
            row = conn.execute(
                "SELECT conversation_id AS id, user_id, title, created_at, updated_at "
                "FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (cur.lastrowid, user_id),
            ).fetchone()
            return dict(row)
    finally:
        conn.close()


def list_conversations(
    user_id: int,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[dict], int]:

    if not 1 <= limit <= 100:
        raise InvalidInput("Limit must be between 1 and 100.")

    if offset < 0:
        raise InvalidInput("Offset cannot be negative.")

    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT conversation_id AS id, user_id, title,
                   created_at, updated_at
            FROM conversations
            WHERE user_id = ?
            ORDER BY updated_at DESC, conversation_id DESC
            LIMIT ? OFFSET ?
            """,
            (user_id, limit, offset),
        ).fetchall()

        total_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM conversations
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()[0]

        return [dict(row) for row in rows], total_count

    finally:
        conn.close()


def get_conversation(user_id: int, conversation_id: int) -> dict | None:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT conversation_id AS id, user_id, title, created_at, updated_at "
            "FROM conversations WHERE conversation_id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_conversation_messages(user_id: int, conversation_id: int) -> list[dict]:
    """Saved messages, each with the metadata of its images ("attachments")."""
    from backend.service import attachments  # it imports this module

    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT message_id AS id, conversation_id, user_id, role, content, created_at
                 FROM messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY id""",
            (conversation_id, user_id),
        ).fetchall()
        images = attachments.metadata_by_message(conn, user_id, conversation_id)
        return [{**dict(row), "attachments": images.get(row["id"], [])} for row in rows]
    finally:
        conn.close()


def edit_conversation_message(
    user_id: int,
    conversation_id: int,
    message_id: int,
    content: str,
) -> tuple[bool, str]:
    """Edit a user message and remove every later message atomically."""
    content = content.strip()
    if not content:
        raise InvalidInput("Message content must not be empty.")

    conn = get_connection()
    try:
        with conn:
            message = conn.execute(
                """SELECT message_id, role
                     FROM messages
                    WHERE message_id = ? AND conversation_id = ?
                      AND user_id = ?""",
                (message_id, conversation_id, user_id),
            ).fetchone()
            if message is None or message["role"] != "user":
                return False, ""

            # Deleting by message ID uses SQLite's creation order: everything
            # after this user message is part of the abandoned branch.
            conn.execute(
                """DELETE FROM messages
                  WHERE conversation_id = ? AND user_id = ?
                    AND message_id > ?""",
                (conversation_id, user_id, message_id),
            )
            conn.execute(
                """UPDATE messages SET content = ?
                  WHERE message_id = ? AND conversation_id = ? AND user_id = ?""",
                (content, message_id, conversation_id, user_id),
            )
            _drop_drafts_for(conn, message_id)
            conn.execute(
                """UPDATE conversations SET updated_at = CURRENT_TIMESTAMP
                  WHERE conversation_id = ? AND user_id = ?""",
                (conversation_id, user_id),
            )
            return True, content
    finally:
        conn.close()


def turn_keys(
    user_id: int,
    conversation_id: int,
    anchor: int,
    prompt: str,
    attachment_ids: list[int],
    mode: str,
    create_anchor: int | None = None,
) -> tuple[str, int]:
    """The (seed, create anchor) a turn's creates are keyed on.

    A failed or empty-stopped turn saves nothing, so the next message gets the
    same anchor. A new message stores a seed from its own text and files, so
    the same text again (a resend) revises the earlier items and a different
    text makes new ones. Edit and regenerate use what is already stored.

    `create_anchor` (new messages only) is the stopped turn's anchor when the
    prompt resends a stopped reply (see create_anchor). The seed is then the
    stopped turn's, and a row for `anchor` remembers both, so a later edit or
    regenerate of the resent turn keys its creates the same way.
    """
    fresh = hashlib.sha256(
        json.dumps([prompt, sorted(attachment_ids)], ensure_ascii=False)
        .encode("utf-8", "surrogatepass")
    ).hexdigest()
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")

            def stored(at):
                return conn.execute(
                    """SELECT seed, create_anchor FROM turn_seeds
                        WHERE user_id = ? AND conversation_id = ? AND anchor = ?""",
                    (user_id, conversation_id, at),
                ).fetchone()

            def store(at, seed, create_at):
                conn.execute(
                    """INSERT OR REPLACE INTO turn_seeds
                           (user_id, conversation_id, anchor, seed, create_anchor)
                       VALUES (?, ?, ?, ?, ?)""",
                    (user_id, conversation_id, at, seed, create_at),
                )

            row = stored(anchor)
            if mode != "message":
                if row is not None:
                    return row["seed"], (
                        anchor if row["create_anchor"] is None else row["create_anchor"])
                store(anchor, fresh, None)
                return fresh, anchor
            at = anchor if create_anchor is None else create_anchor
            earlier = stored(at)
            seed = fresh
            if earlier is None or earlier["seed"] != seed:
                store(at, seed, None)
            if at != anchor:
                store(anchor, seed, at)
            elif row is None or row["seed"] != seed or row["create_anchor"] is not None:
                store(anchor, seed, None)
            return seed, at
    finally:
        conn.close()


def turn_seed(user_id, conversation_id, anchor, prompt, attachment_ids, mode) -> str:
    """The seed alone (see turn_keys)."""
    return turn_keys(
        user_id, conversation_id, anchor, prompt, attachment_ids, mode)[0]


def turn_anchor(
    user_id: int, conversation_id: int, before_message_id: int | None = None,
    regenerating: int | None = None,
) -> int:
    """The id of the last message a turn builds on, or 0 for the first turn.

    `regenerating` is the assistant reply being replaced: its turn builds on
    the message before that reply's prompt, as the original turn did. Taking
    the newest message instead anchored the turn on the reply itself, so
    saving it dropped the drafts it had just made (drop_drafts_from).
    """
    conn = get_connection()
    try:
        if regenerating is not None:
            prompt = conn.execute(
                """SELECT MAX(message_id) AS id FROM messages
                    WHERE conversation_id = ? AND user_id = ? AND role = 'user'
                      AND message_id < ?""",
                (conversation_id, user_id, regenerating),
            ).fetchone()["id"]
            before_message_id = prompt if prompt is not None else regenerating
        row = conn.execute(
            """SELECT MAX(message_id) AS anchor FROM messages
                WHERE conversation_id = ? AND user_id = ?
                  AND (? IS NULL OR message_id < ?)""",
            (conversation_id, user_id, before_message_id, before_message_id),
        ).fetchone()
        return row["anchor"] or 0
    finally:
        conn.close()


def create_anchor(
    user_id: int, conversation_id: int, message: str, turn_anchor: int,
) -> int:
    """The anchor the creates of a new message are keyed on.

    Sending the exact prompt of a reply that Stop saved (the last user and
    assistant messages, with a 'stopped' claim) repeats that turn, so its
    items are revised: this returns that turn's anchor. Any other message
    keeps `turn_anchor`.
    """
    if not message.strip():
        return turn_anchor
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT message_id, role, content FROM messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY message_id DESC LIMIT 2""",
            (conversation_id, user_id),
        ).fetchall()
        if (len(rows) != 2 or rows[0]["role"] != "assistant"
                or rows[1]["role"] != "user" or rows[1]["content"] != message):
            return turn_anchor
        user_message_id = rows[1]["message_id"]
        stopped = conn.execute(
            """SELECT 1 FROM conversation_response_requests
                WHERE conversation_id = ? AND user_id = ?
                  AND kind = 'stopped' AND user_message_id = ?""",
            (conversation_id, user_id, user_message_id),
        ).fetchone()
        if stopped is None:
            return turn_anchor
        before = conn.execute(
            """SELECT MAX(message_id) AS anchor FROM messages
                WHERE conversation_id = ? AND user_id = ? AND message_id < ?""",
            (conversation_id, user_id, user_message_id),
        ).fetchone()
        return before["anchor"] or 0
    finally:
        conn.close()


def get_regeneration_context(
    user_id: int,
    conversation_id: int,
    assistant_message_id: int,
) -> tuple[bool, str, list[dict]]:
    """Find the assistant's preceding user message and history before it."""
    conn = get_connection()
    try:
        assistant = conn.execute(
            """SELECT message_id
                 FROM messages
                WHERE message_id = ? AND conversation_id = ?
                  AND user_id = ? AND role = 'assistant'""",
            (assistant_message_id, conversation_id, user_id),
        ).fetchone()
        if assistant is None:
            return False, "", []

        user_message = conn.execute(
            """SELECT message_id, content
                 FROM messages
                WHERE conversation_id = ? AND user_id = ?
                  AND role = 'user' AND message_id < ?
                ORDER BY message_id DESC
                LIMIT 1""",
            (conversation_id, user_id, assistant_message_id),
        ).fetchone()
        if user_message is None:
            return False, "", []

        history = conn.execute(
            """SELECT role, content
                 FROM messages
                WHERE conversation_id = ? AND user_id = ?
                  AND message_id < ? AND role IN ('user', 'assistant')
                ORDER BY message_id""",
            (conversation_id, user_id, user_message["message_id"]),
        ).fetchall()
        return True, user_message["content"], [dict(row) for row in history]
    finally:
        conn.close()


def preceding_user_message_id(
    user_id: int, conversation_id: int, assistant_message_id: int
) -> int | None:
    """The user message an assistant reply answers, or None."""
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT message_id FROM messages
                WHERE conversation_id = ? AND user_id = ?
                  AND role = 'user' AND message_id < ?
                ORDER BY message_id DESC
                LIMIT 1""",
            (conversation_id, user_id, assistant_message_id),
        ).fetchone()
        return None if row is None else row["message_id"]
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Stopped drafts
# --------------------------------------------------------------------------- #
class ReplyStopped(Exception):
    """Stop claimed or saved this request first, so the reply must not replace anything."""


def _request_kind(conn, user_id, conversation_id, request_id) -> str | None:
    """None if the request saved nothing yet, else its kind: 'reply', 'draft',
    'stopping' (a Stop claimed it), or 'stopped' (a Stop saved the partial reply)."""
    row = conn.execute(
        """SELECT kind FROM conversation_response_requests
            WHERE conversation_id = ? AND user_id = ? AND request_id = ?""",
        (conversation_id, user_id, request_id),
    ).fetchone()
    return None if row is None else row["kind"]


def _claim_draft_request(conn, user_id, conversation_id, request_id) -> None:
    conn.execute(
        """INSERT INTO conversation_response_requests
           (conversation_id, user_id, request_id, kind)
           VALUES (?, ?, ?, 'draft')""",
        (conversation_id, user_id, request_id),
    )


def claim_stop(user_id: int, conversation_id: int, request_id: str) -> str:
    """Mark a request as being stopped, before its reply is cancelled.

    The service's own save of the full reply then finds the claim and saves
    nothing; the Stop's save of the text so far takes the claim over (the
    service's and the orchestrator's: the first wins, the other is a no-op).
    Returns "claimed", or "already_completed" if the full reply was saved first.
    """
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            owned = conn.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if owned is None:
                raise ConversationNotFound
            kind = _request_kind(conn, user_id, conversation_id, request_id)
            if kind is None:
                conn.execute(
                    """INSERT INTO conversation_response_requests
                       (conversation_id, user_id, request_id, kind)
                       VALUES (?, ?, ?, 'stopping')""",
                    (conversation_id, user_id, request_id),
                )
                return "claimed"
            return "already_completed" if kind == "reply" else "claimed"
    finally:
        conn.close()


def _set_request_kind(conn, user_id, conversation_id, request_id, kind) -> None:
    conn.execute(
        """UPDATE conversation_response_requests SET kind = ?
            WHERE conversation_id = ? AND user_id = ? AND request_id = ?""",
        (kind, conversation_id, user_id, request_id),
    )


def _drop_drafts_for(conn, message_id: int) -> None:
    conn.execute("DELETE FROM stopped_drafts WHERE target_message_id = ?", (message_id,))


# The cards a saved reply keeps (reply_changes): tool -> (kind, id field).
# A rerun's revised add reads as its update (`undoKind` in chatStore.js).
CHANGE_CARDS = {
    "update_note": ("note", "note_id"),
    "save_note": ("note", "note_id"),
    "update_memory": ("memory", "memory_id"),
    "save_memory": ("memory", "memory_id"),
    "update_task": ("task", "task_id"),
    "create_task": ("task", "task_id"),
}


def drop_reply_changes(conn, user_id: int, kind: str, item_id: int | None = None) -> None:
    """Forget the Undo cards of an item (or, with no id, of every item of the
    kind): it changed or went, so their `before` must not be written back.
    Call it inside the transaction that changes the item."""
    if item_id is None:
        conn.execute(
            "DELETE FROM reply_changes WHERE user_id = ? AND kind = ?", (user_id, kind))
    else:
        conn.execute(
            "DELETE FROM reply_changes WHERE user_id = ? AND kind = ? AND item_id = ?",
            (user_id, kind, item_id))


# The create operation whose fields `_unchanged_since` compares, by kind.
_KIND_OPERATION = {"note": "save_note", "memory": "save_memory", "task": "create_task"}


def _store_reply_changes(conn, user_id: int, conversation_id: int, message_id: int,
                         changes) -> None:
    """Keep a saved reply's update cards; an item keeps only its newest card.

    A card is kept only while its item still holds what the change wrote
    (`undo.after`) and, for a task, is not done: the user may have edited it
    (or the turn ticked it) before the reply was saved, and Undo must never
    write old values over that."""
    for card in changes:
        kind, id_field = CHANGE_CARDS[card["tool"]]
        item_id = card["result"][id_field]
        drop_reply_changes(conn, user_id, kind, item_id)
        operation = _KIND_OPERATION[kind]
        current = _turn_item(conn, operation, user_id, item_id)
        if current is None or not _unchanged_since(
                operation, card["result"]["undo"]["after"], current):
            continue
        conn.execute(
            """INSERT INTO reply_changes
               (user_id, conversation_id, message_id, kind, item_id, card_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (user_id, conversation_id, message_id, kind, item_id, json.dumps(card)),
        )


def list_reply_changes(user_id: int, conversation_id: int) -> dict[int, list[dict]]:
    """The update cards of a conversation's replies, by message id, oldest first."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT message_id, card_json FROM reply_changes
                WHERE user_id = ? AND conversation_id = ?
                ORDER BY change_id""",
            (user_id, conversation_id),
        ).fetchall()
    finally:
        conn.close()
    cards: dict[int, list[dict]] = {}
    for row in rows:
        try:
            card = json.loads(row["card_json"])
        except ValueError as exc:
            # One bad row must not stop the conversation from loading.
            logger.warning("Skipped an unreadable change card: message %s, %s",
                           row["message_id"], type(exc).__name__)
            continue
        cards.setdefault(row["message_id"], []).append(card)
    return cards


def _revision(conn, user_id: int, conversation_id: int) -> str:
    rows = conn.execute(
        """SELECT message_id, role, content, created_at FROM messages
            WHERE conversation_id = ? AND user_id = ? ORDER BY message_id""",
        (conversation_id, user_id),
    ).fetchall()
    canonical = json.dumps(
        [[row["message_id"], row["role"], row["content"], str(row["created_at"])]
         for row in rows]
    )
    return hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).hexdigest()


def conversation_revision(user_id: int, conversation_id: int) -> str:
    """A fingerprint of the saved messages; it changes whenever they do."""
    conn = get_connection()
    try:
        return _revision(conn, user_id, conversation_id)
    finally:
        conn.close()


def save_stopped_draft(
    user_id: int,
    conversation_id: int,
    mode: str,
    target_message_id: int,
    content: str,
    prompt: str,
    request_id: str,
    revision: str,
    require_claim: bool = False,
) -> str:
    """Keep a stopped edit or regeneration without touching any message.

    Returns "saved", "already_completed" (the full reply was committed first) or
    "stale" (the history changed since the reply started). The first save of a
    request wins; repeating it changes nothing, even after the draft is gone.
    `require_claim` is the service's own save of a stopped reply: with no
    Stop claim ('stopping') it writes nothing and returns "not_claimed".
    """
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            owned = conn.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if owned is None:
                raise ConversationNotFound
            kind = _request_kind(conn, user_id, conversation_id, request_id)
            if require_claim and kind is None:
                return "not_claimed"
            if kind is not None and kind != "stopping":
                return "saved" if kind == "draft" else "already_completed"
            target = conn.execute(
                """SELECT 1 FROM messages
                    WHERE message_id = ? AND conversation_id = ?
                      AND user_id = ? AND role = ?""",
                (target_message_id, conversation_id, user_id,
                 "user" if mode == "edit" else "assistant"),
            ).fetchone()
            if target is None or _revision(conn, user_id, conversation_id) != revision:
                return "stale"
            _drop_drafts_for(conn, target_message_id)  # one per message: newest wins
            conn.execute(
                """INSERT INTO stopped_drafts
                   (conversation_id, user_id, mode, target_message_id, prompt, content)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (conversation_id, user_id, mode, target_message_id, prompt, content),
            )
            if kind == "stopping":  # the Stop's own claim
                _set_request_kind(conn, user_id, conversation_id, request_id, "draft")
            else:
                _claim_draft_request(conn, user_id, conversation_id, request_id)
            return "saved"
    finally:
        conn.close()


def list_stopped_drafts(user_id: int, conversation_id: int) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT draft_id, mode, target_message_id, prompt, content, created_at
                 FROM stopped_drafts
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY draft_id""",
            (conversation_id, user_id),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def delete_stopped_draft(user_id: int, conversation_id: int, draft_id: int) -> bool:
    conn = get_connection()
    try:
        with conn:
            deleted = conn.execute(
                """DELETE FROM stopped_drafts
                    WHERE draft_id = ? AND conversation_id = ? AND user_id = ?""",
                (draft_id, conversation_id, user_id),
            )
            return deleted.rowcount > 0
    finally:
        conn.close()


def get_edit_context(
    user_id: int,
    conversation_id: int,
    message_id: int,
) -> tuple[bool, list[dict]]:
    """History before one of the user's own messages. Changes nothing."""
    conn = get_connection()
    try:
        target = conn.execute(
            """SELECT 1 FROM messages
                WHERE message_id = ? AND conversation_id = ?
                  AND user_id = ? AND role = 'user'""",
            (message_id, conversation_id, user_id),
        ).fetchone()
        if target is None:
            return False, []
        history = conn.execute(
            """SELECT role, content
                 FROM messages
                WHERE conversation_id = ? AND user_id = ? AND message_id < ?
                ORDER BY message_id""",
            (conversation_id, user_id, message_id),
        ).fetchall()
        return True, [dict(row) for row in history]
    finally:
        conn.close()


def replace_edited_turn(
    user_id: int,
    conversation_id: int,
    message_id: int,
    content: str,
    response: str,
    request_id: str = "",
    keep_drafts: list[int] | None = None,
    keep_tracker_drafts: list[int] | None = None,
    changes=(),
) -> bool:
    """Save a finished edit: new text, new reply, later messages removed.

    `changes` are the reply's update cards (tool_result objects with an
    `undo`), kept with the new reply (reply_changes).

    Journal drafts from the replaced turns go too, except `keep_drafts`
    (the ones the edited message's new reply made).
    """
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if request_id:
                kind = _request_kind(conn, user_id, conversation_id, request_id)
                if kind in ("draft", "stopping"):
                    raise ReplyStopped
                if kind is not None:
                    return True

            target = conn.execute(
                """SELECT 1 FROM messages
                    WHERE message_id = ? AND conversation_id = ?
                      AND user_id = ? AND role = 'user'""",
                (message_id, conversation_id, user_id),
            ).fetchone()
            if target is None:
                return False

            # The removed replies' changes still stand: park their cards on
            # the edited message (kept), then give them to the new reply.
            # An item has one card at most, so none needs a tie-break here;
            # the new reply's own card for an item replaces a moved one.
            conn.execute(
                """UPDATE reply_changes SET message_id = ?
                  WHERE conversation_id = ? AND user_id = ? AND message_id > ?""",
                (message_id, conversation_id, user_id, message_id),
            )
            conn.execute(
                """DELETE FROM messages
                  WHERE conversation_id = ? AND user_id = ?
                    AND message_id > ?""",
                (conversation_id, user_id, message_id),
            )
            conn.execute(
                """UPDATE messages SET content = ?
                  WHERE message_id = ? AND conversation_id = ? AND user_id = ?""",
                (content, message_id, conversation_id, user_id),
            )
            _drop_drafts_for(conn, message_id)
            from backend.service import journal, trackers

            before = conn.execute(
                """SELECT MAX(message_id) AS anchor FROM messages
                    WHERE conversation_id = ? AND user_id = ? AND message_id < ?""",
                (conversation_id, user_id, message_id),
            ).fetchone()["anchor"] or 0
            journal.drop_drafts_from(conn, user_id, conversation_id, before, keep_drafts)
            trackers.drop_drafts_from(
                conn, user_id, conversation_id, before, keep_tracker_drafts)
            reply_id = conn.execute(
                """INSERT INTO messages
                   (conversation_id, user_id, role, content)
                   VALUES (?, ?, 'assistant', ?)""",
                (conversation_id, user_id, response),
            ).lastrowid
            conn.execute(
                """UPDATE reply_changes SET message_id = ?
                  WHERE conversation_id = ? AND user_id = ? AND message_id = ?""",
                (reply_id, conversation_id, user_id, message_id),
            )
            _store_reply_changes(conn, user_id, conversation_id, reply_id, changes)
            if request_id:
                conn.execute(
                    """INSERT INTO conversation_response_requests
                       (conversation_id, user_id, request_id)
                       VALUES (?, ?, ?)""",
                    (conversation_id, user_id, request_id),
                )
            conn.execute(
                """UPDATE conversations SET updated_at = CURRENT_TIMESTAMP
                  WHERE conversation_id = ? AND user_id = ?""",
                (conversation_id, user_id),
            )
            return True
    finally:
        conn.close()


def replace_assistant_response(
    user_id: int,
    conversation_id: int,
    assistant_message_id: int,
    response: str,
    request_id: str = "",
    changes=(),
) -> bool:
    """Replace one assistant response atomically and prevent duplicate retries.

    The message keeps its id, so the cards of the replaced reply stay with
    the new one; `changes` adds the new reply's own (newest per item).
    """
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")  # the duplicate check is part of the write
            if request_id:
                kind = _request_kind(conn, user_id, conversation_id, request_id)
                if kind in ("draft", "stopping"):
                    raise ReplyStopped
                if kind is not None:
                    return True

            assistant = conn.execute(
                """SELECT message_id
                     FROM messages
                    WHERE message_id = ? AND conversation_id = ?
                      AND user_id = ? AND role = 'assistant'""",
                (assistant_message_id, conversation_id, user_id),
            ).fetchone()
            if assistant is None:
                return False

            # Regeneration branches from this response: discard any later turns
            # so stale answers cannot remain after the new branch.
            conn.execute(
                """DELETE FROM messages
                  WHERE conversation_id = ? AND user_id = ?
                    AND message_id > ?""",
                (conversation_id, user_id, assistant_message_id),
            )

            conn.execute(
                """UPDATE messages SET content = ?, created_at = CURRENT_TIMESTAMP
                  WHERE message_id = ? AND conversation_id = ? AND user_id = ?""",
                (response, assistant_message_id, conversation_id, user_id),
            )
            _drop_drafts_for(conn, assistant_message_id)
            _store_reply_changes(
                conn, user_id, conversation_id, assistant_message_id, changes)
            from backend.service import journal, trackers

            # Later turns are gone; this prompt's own drafts still fit it.
            journal.drop_drafts_from(conn, user_id, conversation_id, assistant_message_id)
            trackers.drop_drafts_from(conn, user_id, conversation_id, assistant_message_id)
            if request_id:
                conn.execute(
                    """INSERT INTO conversation_response_requests
                       (conversation_id, user_id, request_id)
                       VALUES (?, ?, ?)""",
                    (conversation_id, user_id, request_id),
                )
            conn.execute(
                """UPDATE conversations SET updated_at = CURRENT_TIMESTAMP
                  WHERE conversation_id = ? AND user_id = ?""",
                (conversation_id, user_id),
            )
            return True
    finally:
        conn.close()


def delete_conversation(user_id: int, conversation_id: int) -> bool:
    conn = get_connection()
    try:
        with conn:
            owned = conn.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if owned is None:
                return False
            deleted = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
            return deleted.rowcount == 1
    finally:
        conn.close()


def conversation_title_from_message(message: str, has_images: bool = False) -> str:
    """Make a short sidebar title from the first user message."""
    if has_images and not message.strip():
        return "Image"
    title = re.split(r"(?<=[.!?])\s+|\r?\n", message.strip(), maxsplit=1)[0]
    title = title.strip(" \t\r\n.,!?;:-")
    title = re.sub(
        r"^(?:please\s+)?(?:can you help me|could you help me|can you|could you|"
        r"help me|remember that|i want to|i need to)\s+",
        "",
        title,
        flags=re.IGNORECASE,
    )
    if not title:
        return "New chat"

    # Keep a whole-word title where possible so sidebar labels stay readable.
    if len(title) > 48:
        shortened = title[:48]
        if " " in shortened:
            shortened = shortened.rsplit(" ", 1)[0]
        title = shortened.rstrip(" ,.:;!?")
    return title[0].upper() + title[1:]


def save_conversation(
    user_id: int,
    conversation_id: int,
    user_content: str,
    assistant_content: str,
    request_id: str = "",
    attachment_ids=(),
    keep_drafts: list[int] | None = None,
    keep_tracker_drafts: list[int] | None = None,
    keep_clear_cards: list[str] | None = None,
    stop_save: bool = False,
    changes=(),
    require_claim: bool = False,
) -> str:
    """Save one question and reply, once per request_id.

    `changes` are the reply's update cards (tool_result objects with an
    `undo`), kept with the saved reply (reply_changes). A stopped reply's
    save passes none.

    `stop_save` is the Stop's save of the partial text. It takes over a Stop's
    claim ('stopping'); the service's own save of the full reply raises
    ReplyStopped when it finds one. Both the service and the orchestrator
    make a stop save: whichever commits first wins, and the other gets
    "saved" (kind 'stopped'), even with other text. `require_claim` (the
    service's) writes nothing without a claim and returns "not_claimed".

    `attachment_ids` (pending uploads) are linked to the user message in the
    same transaction; an unusable one raises InvalidInput and saves nothing.
    Given `keep_drafts` / `keep_tracker_drafts` (the journal and tracker
    drafts this reply made or corrected), every other pending draft of the
    conversation is dropped with the save: a new message moves on from the
    cards of earlier turns. A stopped reply's save passes neither and keeps
    them.
    Returns "saved", or "already_completed" if this request already saved a
    reply other than `assistant_content`.
    """
    from backend.service import attachments  # it imports this module

    if require_claim and not request_id:
        return "not_claimed"  # a claim is found by its request id
    conn = get_connection()
    try:
        with conn:
            # Lock first, so the duplicate check below and the insert are one
            # step: on Stop the orchestrator and the service save at once.
            conn.execute("BEGIN IMMEDIATE")
            conversation = conn.execute(
                "SELECT title FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if conversation is None:
                raise ConversationNotFound

            # A request ID prevents duplicate response pairs when a WebSocket
            # completion/retry is delivered more than once.
            if request_id:
                existing_kind = _request_kind(conn, user_id, conversation_id, request_id)
                if require_claim and existing_kind is None:
                    return "not_claimed"
                if existing_kind == "stopping" and not stop_save:
                    raise ReplyStopped
                if stop_save and existing_kind == "stopped":
                    return "saved"  # the other side's stop save came first
                claimed = existing_kind == "stopping"
                if existing_kind is not None and not claimed:
                    # The same text again is a retry of this very save.
                    same = conn.execute(
                        """SELECT 1 FROM messages
                            WHERE conversation_id = ? AND user_id = ?
                              AND role = 'assistant' AND content = ?""",
                        (conversation_id, user_id, assistant_content),
                    ).fetchone()
                    return "saved" if same else "already_completed"
                if claimed:
                    _set_request_kind(
                        conn, user_id, conversation_id, request_id, "stopped")
                else:
                    conn.execute(
                        """INSERT INTO conversation_response_requests
                           (conversation_id, user_id, request_id, kind)
                           VALUES (?, ?, ?, ?)""",
                        (conversation_id, user_id, request_id,
                         "stopped" if stop_save else "reply"),
                    )

            # After an edit the (edited) user message is already stored and has
            # no answer yet. Saving it again would show the prompt twice, so in
            # that case only the assistant reply is appended.
            last = conn.execute(
                """SELECT message_id, role, content FROM messages
                    WHERE conversation_id = ? AND user_id = ?
                    ORDER BY message_id DESC LIMIT 1""",
                (conversation_id, user_id),
            ).fetchone()
            user_already_saved = (
                last is not None
                and last["role"] == "user"
                and last["content"] == user_content
            )
            insert = """INSERT INTO messages
                        (conversation_id, user_id, role, content)
                        VALUES (?, ?, ?, ?)"""
            if user_already_saved:
                user_message_id = last["message_id"]
            else:
                user_message_id = conn.execute(
                    insert, (conversation_id, user_id, "user", user_content)
                ).lastrowid
            reply_id = conn.execute(
                insert, (conversation_id, user_id, "assistant", assistant_content)
            ).lastrowid
            _store_reply_changes(conn, user_id, conversation_id, reply_id, changes)
            if stop_save and request_id:
                conn.execute(
                    """UPDATE conversation_response_requests SET user_message_id = ?
                        WHERE conversation_id = ? AND user_id = ? AND request_id = ?""",
                    (user_message_id, conversation_id, user_id, request_id),
                )
            attachments.link_to_message(conn, user_id, user_message_id, attachment_ids)
            if keep_drafts is not None or keep_tracker_drafts is not None:
                from backend.service import journal, trackers

                journal.drop_drafts_from(conn, user_id, conversation_id, 0, keep_drafts or [])
                trackers.drop_drafts_from(
                    conn, user_id, conversation_id, 0, keep_tracker_drafts or [])
                # Cards asked for now: "action" keeps that delete-all,
                # "action:scope" one single delete.
                kept = list(keep_clear_cards or [])
                marks = ",".join("?" * len(kept))
                conn.execute(
                    f"""DELETE FROM pending_confirmations
                         WHERE user_id = ? AND conversation_id = ?
                           {f"AND action NOT IN ({marks})" if kept else ''}
                           {f"AND action || ':' || scope NOT IN ({marks})" if kept else ''}""",
                    (user_id, conversation_id, *kept, *kept))
            title = conversation["title"]
            if title == "New chat":
                # Set the title once, from the first user message only.
                title = conversation_title_from_message(
                    user_content, has_images=bool(attachment_ids)
                )
            conn.execute(
                """UPDATE conversations
                      SET title = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE conversation_id = ? AND user_id = ?""",
                (title, conversation_id, user_id),
            )
            return "saved"
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Notes
# --------------------------------------------------------------------------- #
class IdempotencyConflict(InvalidInput):
    """Raised when an idempotency key is reused for a different request."""


class IdempotencyInProgress(TimeoutError):
    """Raised when a concurrent request owns the processing lease."""


def _payload_hash(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


IDEMPOTENCY_TTL_SECONDS = 7 * 24 * 3600
# Keys made from a chat turn and a tool call's arguments (see gemini_chat).
TURN_KEY_PREFIX = "turn:"
NOTE_WRITES = ("save_note", "update_note")
TASK_WRITES = ("create_task", "update_task", "edit_task")


def _purge_expired(conn) -> None:
    """Drop expired sessions and confirmations, and retry records too old to use."""
    now = int(time.time())
    conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
    conn.execute("DELETE FROM pending_confirmations WHERE expires_at <= ?", (now,))
    conn.execute(
        "DELETE FROM api_idempotency WHERE updated_at < ?",
        (now - IDEMPOTENCY_TTL_SECONDS,),
    )
    # attachments imports db, so import it here rather than at module top.
    from backend.service import attachments

    attachments.purge_attachments(conn, now)


def _forget_stored_text(
    conn, user_id: int, operations: tuple[str, ...], entity_id: int | None = None
) -> None:
    """Blank the text that stored retry responses copied from deleted items."""
    # Saved agent state may quote the deleted item in tool results. It is
    # rebuilt from messages on the next turn, so dropping it loses nothing.
    conn.execute("DELETE FROM agent_checkpoints WHERE user_id = ?", (user_id,))
    placeholders = ",".join("?" for _ in operations)
    rows = conn.execute(
        f"""SELECT idempotency_key, response_json FROM api_idempotency
             WHERE user_id = ? AND operation IN ({placeholders})
               AND response_json IS NOT NULL""",
        (user_id, *operations),
    ).fetchall()
    for row in rows:
        stored = json.loads(row["response_json"])
        if entity_id is not None and stored.get("id") != entity_id:
            continue
        if row["idempotency_key"].startswith(TURN_KEY_PREFIX):
            # Asking again must create the item again, not report the deleted one.
            conn.execute(
                """DELETE FROM api_idempotency
                    WHERE user_id = ? AND idempotency_key = ?""",
                (user_id, row["idempotency_key"]),
            )
            continue
        # `before` is what an update replaced (kept for its undo card).
        for record in (stored, stored.get("before")):
            if not isinstance(record, dict):
                continue
            for field in ("title", "content"):
                if field in record:
                    record[field] = ""
        conn.execute(
            """UPDATE api_idempotency SET response_json = ?
                WHERE user_id = ? AND idempotency_key = ?""",
            (json.dumps(stored, sort_keys=True), user_id, row["idempotency_key"]),
        )


def _turn_item(conn, operation: str, user_id: int, item_id) -> dict | None:
    """The current fields of the item a turn create made, or None if gone."""
    from backend.service import text_items

    if operation == "create_task":
        row = conn.execute(
            "SELECT * FROM tasks WHERE id = ? AND user_id = ?", (item_id, user_id)
        ).fetchone()
        return None if row is None else _task_from_row(row)
    kind = text_items.NOTE if operation == "save_note" else text_items.MEMORY
    row = conn.execute(
        "SELECT title, content FROM items WHERE id = ? AND user_id = ? AND kind = ?",
        (item_id, user_id, kind.name),
    ).fetchone()
    return None if row is None else {
        "id": item_id, "title": row["title"], "content": row["content"], "created_at": ""}


def _repeat_response(operation: str, stored: dict, current: dict) -> dict:
    """What a repeat returns: the stored response while the user has not
    touched the item, else its current values (same shape) and
    `changed_since`, which the caller moves to the browser only. The stored
    response itself is never rewritten."""
    if _unchanged_since(operation, stored, current):
        return stored
    return {**current, "changed_since": True}


def _unchanged_since(operation: str, stored: dict, current: dict) -> bool:
    """True if the user has not changed (or ticked) the item since it was stored."""
    if operation == "create_task":
        fields = ("title", "due_at_utc", "legacy_due_date")
        if current["completed"]:
            return False
    else:
        fields = ("title", "content")
    return all(stored.get(field) == current.get(field) for field in fields)


def _revise_turn_item(conn, operation: str, user_id: int, item_id: int, payload: dict) -> dict:
    """Give the item the payload's values. The result keeps `before`, for Undo."""
    from backend.service import text_items

    if operation == "create_task":
        result = edit_task_in_transaction(
            conn, user_id, item_id, payload["title"], payload["due_at_local"]
        )
    else:
        kind = text_items.NOTE if operation == "save_note" else text_items.MEMORY
        result = text_items.update_in_transaction(
            conn, kind, user_id, item_id, payload["title"], payload["content"]
        )
    return {k: v for k, v in result.items() if k != "found"}


def run_turn_create(
    user_id: int,
    key: str,
    operation: str,
    payload: dict,
    execute,
    claimed: set,
) -> tuple[str, dict, str]:
    """Run a create keyed on a turn slot ("turn:<turn>:<slot>", gemini_chat).

    A rerun of a turn (resend, edit, regenerate) takes the same slots, so it
    must not add its items again, nor overwrite anything the user kept:
    1. A slot of this turn and tool that stored the same values, whose item
       still exists and was not returned this turn, is returned as it is.
    2. Else this slot's item is revised to the new values, only if it still
       exists, the user has not changed (or ticked) it since, and it was not
       returned this turn. The response keeps `before`, for an Undo card.
    3. Else a new item is made at the next free slot.
    `claimed` holds (operation, id) of the items this turn returned; the one
    returned here is added. Returns (outcome, response, key used), outcome
    being "repeated", "revised" or "created".
    """
    prefix, _, slot_text = key.rpartition(":")
    prefix += ":"
    slot = int(slot_text)
    payload_hash = _payload_hash(payload)

    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            rows = conn.execute(
                """SELECT idempotency_key, operation, payload_hash, status,
                          response_json
                     FROM api_idempotency
                    WHERE user_id = ? AND idempotency_key >= ?
                      AND idempotency_key < ?""",
                (user_id, prefix, prefix[:-1] + ";"),
            ).fetchall()
            by_slot = {}
            for row in rows:
                tail = row["idempotency_key"][len(prefix):]
                if tail.isdigit():
                    by_slot[int(tail)] = row

            def usable(row):
                """The stored response if its item exists and is unclaimed."""
                if row["status"] != "completed" or row["operation"] != operation:
                    return None, None
                stored = json.loads(row["response_json"])
                if (operation, stored.get("id")) in claimed:
                    return None, None
                return stored, _turn_item(conn, operation, user_id, stored.get("id"))

            def keep(stored, at):
                claimed.add((operation, stored.get("id")))
                return stored, f"{prefix}{at}"

            # 1. The same values stored on any slot: this slot first.
            own = by_slot.get(slot)
            if (own is not None and own["status"] == "completed"
                    and own["operation"] == operation
                    and own["payload_hash"] == payload_hash):
                stored = json.loads(own["response_json"])
                current = _turn_item(conn, operation, user_id, stored.get("id"))
                if current is not None:
                    keep(stored, slot)
                    return ("repeated", _repeat_response(operation, stored, current),
                            f"{prefix}{slot}")
            for at in sorted(by_slot):
                row = by_slot[at]
                if row["payload_hash"] != payload_hash:
                    continue
                stored, current = usable(row)
                if current is not None:
                    keep(stored, at)
                    return ("repeated", _repeat_response(operation, stored, current),
                            f"{prefix}{at}")

            # 2. This slot's item, if the user has not changed it since.
            target = slot
            if own is not None:
                stored, current = usable(own)
                if current is not None and _unchanged_since(operation, stored, current):
                    response = _revise_turn_item(
                        conn, operation, user_id, stored["id"], payload)
                    saved = {k: v for k, v in response.items() if k != "before"}
                    conn.execute(
                        """UPDATE api_idempotency
                              SET payload_hash = ?, response_json = ?, updated_at = ?
                            WHERE user_id = ? AND idempotency_key = ?""",
                        (payload_hash, json.dumps(saved, sort_keys=True), now,
                         user_id, own["idempotency_key"]),
                    )
                    claimed.add((operation, response["id"]))
                    return "revised", response, own["idempotency_key"]
                gone = (own["status"] == "completed" and stored is not None
                        and current is None)
                if not gone:
                    # 3. Kept by the user or by this turn: a new slot.
                    target = max(by_slot) + 1

            response = execute(conn)
            if not isinstance(response, dict):
                raise TypeError("Idempotent mutation responses must be dictionaries.")
            conn.execute(
                """INSERT OR REPLACE INTO api_idempotency
                       (user_id, idempotency_key, operation, payload_hash,
                        status, response_json, lease_until, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'completed', ?, 0, ?, ?)""",
                (user_id, f"{prefix}{target}", operation, payload_hash,
                 json.dumps(response, sort_keys=True), now, now),
            )
            return ("created", *keep(response, target))
    finally:
        conn.close()


def run_idempotent_request(
    user_id: int,
    idempotency_key: str,
    operation: str,
    payload: dict,
    execute,
) -> dict:
    """Run a mutation once per user/key pair and persist its original result.

    A processing row is claimed atomically. A crash leaves it recoverable after
    the short lease expires; concurrent callers wait for completion instead of
    running the mutation twice.
    """
    if not idempotency_key:
        return execute(None)

    key = idempotency_key.strip()
    if not key or len(key) > 128:
        raise InvalidInput("Idempotency key must contain 1 to 128 characters.")

    payload_hash = _payload_hash(payload)
    now = int(time.time())
    lease_until = now + 30

    for _ in range(100):
        conn = get_connection()
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    """SELECT operation, payload_hash, status,
                              response_json, lease_until
                         FROM api_idempotency
                        WHERE user_id = ? AND idempotency_key = ?""",
                    (user_id, key),
                ).fetchone()

                if row is not None:
                    if row["operation"] != operation or row["payload_hash"] != payload_hash:
                        raise IdempotencyConflict(
                            "Idempotency key is already used for a different operation or payload."
                        )
                    if row["status"] == "completed":
                        return json.loads(row["response_json"])

                    if row["lease_until"] > now:
                        conn.rollback()
                        should_wait = True
                        can_execute = False
                    else:
                        conn.execute(
                            """UPDATE api_idempotency
                                  SET lease_until = ?, updated_at = ?
                                WHERE user_id = ? AND idempotency_key = ?""",
                            (lease_until, now, user_id, key),
                        )
                        should_wait = False
                        can_execute = True
                else:
                    conn.execute(
                        """INSERT INTO api_idempotency
                               (user_id, idempotency_key, operation, payload_hash,
                                status, response_json, lease_until, created_at, updated_at)
                           VALUES (?, ?, ?, ?, 'processing', NULL, ?, ?, ?)""",
                        (user_id, key, operation, payload_hash,
                         lease_until, now, now),
                    )
                    should_wait = False
                    can_execute = True

                if not can_execute:
                    pass
                else:
                    # Any failure leaves the "with" block, which rolls back the
                    # mutation together with the key claim.
                    response = execute(conn)
                    if not isinstance(response, dict):
                        raise TypeError(
                            "Idempotent mutation responses must be dictionaries."
                        )
                    conn.execute(
                        """UPDATE api_idempotency
                              SET status = 'completed',
                                  response_json = ?,
                                  lease_until = 0,
                                  updated_at = ?
                            WHERE user_id = ? AND idempotency_key = ?""",
                        (json.dumps(response, sort_keys=True),
                         int(time.time()), user_id, key),
                    )
                    return response
        finally:
            conn.close()

        if should_wait:
            time.sleep(0.05)
            now = int(time.time())
            continue

    raise IdempotencyInProgress(
        "The same idempotent request is still being processed."
    )


def save_note(user_id: int, title: str, content: str) -> int:
    """Insert a note and return its id."""
    from backend.service import text_items
    return text_items.save(text_items.NOTE, user_id, title, content)


def save_note_idempotent(user_id: int, title: str, content: str, idempotency_key: str) -> dict:
    from backend.service import text_items
    return text_items.save_idempotent(text_items.NOTE, user_id, title, content, idempotency_key)


def save_note_idempotent_in_transaction(conn, user_id, title, content) -> dict:
    from backend.service import text_items
    return text_items.save_in_transaction(conn, text_items.NOTE, user_id, title, content)


def update_note(user_id: int, note_id: int, title: str, content: str) -> bool:
    """Update an owned note and queue its replacement vector."""
    from backend.service import text_items
    return text_items.update(text_items.NOTE, user_id, note_id, title, content)


def update_note_idempotent(
    user_id: int, note_id: int, title: str, content: str, idempotency_key: str,
    expected: dict | None = None,
) -> dict:
    from backend.service import text_items
    return text_items.update_idempotent(
        text_items.NOTE, user_id, note_id, title, content, idempotency_key, expected
    )


def search_notes(user_id: int, keyword: str) -> list[dict]:
    """Notes matching words of `keyword`, best first; all notes if it is blank."""
    from backend.service import text_items
    return text_items.search(text_items.NOTE, user_id, keyword)


def get_pending_note_embeddings(limit: int = 20, lease_owner: str | None = None) -> list[dict]:
    from backend.service import text_items
    return text_items.get_pending(limit, lease_owner, kind=text_items.NOTE)


def record_note_embedding_failure(note_id: int, error: str) -> None:
    from backend.service import text_items
    text_items.record_failure(note_id, error)


MIN_TITLE_SEARCH_LENGTH = 4


def search_conversation_titles(
    user_id: int,
    query: str,
    limit: int = 20,
) -> list[dict]:
    """Chats whose title contains the query (ignoring case), newest first."""
    query = query.strip()
    if len(query) < MIN_TITLE_SEARCH_LENGTH:
        raise InvalidInput(
            f"Search needs at least {MIN_TITLE_SEARCH_LENGTH} characters."
        )
    if not 1 <= limit <= 100:
        raise InvalidInput("Search limit must be between 1 and 100.")
    escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT conversation_id, title, updated_at
                 FROM conversations
                WHERE user_id = ? AND title LIKE ? ESCAPE '\\'
                ORDER BY updated_at DESC, conversation_id DESC
                LIMIT ?""",
            (user_id, f"%{escaped}%", limit),
        ).fetchall()
        return [
            {
                "conversation_id": row["conversation_id"],
                "title": row["title"],
                "excerpt": "",
                "updated_at": row["updated_at"],
                "score": 0.0,
            }
            for row in rows
        ]
    finally:
        conn.close()


def _float_vector(values: list[float]) -> list[float]:
    return validate_embedding_vector(values)


def upsert_note_embedding(
    user_id: int, note_id: int, embedding: list[float], model: str, content_hash: str
) -> bool:
    """Idempotently replace the searchable vector for an owned note."""
    from backend.service import text_items
    return text_items.upsert_embedding(
        text_items.NOTE, user_id, note_id, embedding, model, content_hash
    )




def search_notes_hybrid(
    user_id: int, keyword: str, query_embedding: list[float], model: str, limit: int = 20
) -> list[dict]:
    """Combine vector similarity with word matching."""
    from backend.service import text_items
    return text_items.search_hybrid(
        text_items.NOTE, user_id, keyword, query_embedding, model, limit
    )


def clear_notes(user_id: int) -> int:
    """Delete all notes owned by a user and return the number deleted."""
    from backend.service import text_items

    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return text_items.clear_in_transaction(conn, text_items.NOTE, user_id)
    finally:
        conn.close()


def delete_note_idempotent(user_id: int, note_id: int, idempotency_key: str) -> dict:
    from backend.service import text_items
    return text_items.delete_idempotent(text_items.NOTE, user_id, note_id, idempotency_key)


def delete_note(user_id: int, note_id: int) -> bool:
    """Delete one owned note and its searchable vector."""
    from backend.service import text_items
    return text_items.delete(text_items.NOTE, user_id, note_id)


# --------------------------------------------------------------------------- #
# Delete-all confirmations
# --------------------------------------------------------------------------- #
CONFIRMATION_TTL_SECONDS = 10 * 60


class ConfirmationInvalid(InvalidInput):
    """The confirmation is unknown, already used, expired, or someone else's."""


def create_pending_confirmation(
    user_id: int,
    conversation_id: int,
    action: str,
    token: str,
    ttl_seconds: int = CONFIRMATION_TTL_SECONDS,
    scope: str = "",
    one_per_action: bool = True,
) -> None:
    """Remember the one token that may confirm `action` (narrowed to `scope`).

    With `one_per_action` (a delete-all) it replaces the chat's earlier request
    for that action whatever its scope; a single delete has one per item."""
    conn = get_connection()
    try:
        with conn:
            if one_per_action:
                conn.execute(
                    """DELETE FROM pending_confirmations
                        WHERE user_id = ? AND conversation_id = ? AND action = ?""",
                    (user_id, conversation_id, action))
            conn.execute(
                """INSERT INTO pending_confirmations
                       (user_id, conversation_id, action, token_hash, expires_at, scope)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(user_id, conversation_id, action, scope) DO UPDATE SET
                       token_hash = excluded.token_hash,
                       expires_at = excluded.expires_at""",
                (
                    user_id,
                    conversation_id,
                    action,
                    _hash_token(token),
                    int(time.time()) + ttl_seconds,
                    scope,
                ),
            )
    finally:
        conn.close()


def _consume_confirmation(
    conn, user_id: int, action: str, confirmation: tuple[int, str]
) -> str:
    """Use up a confirmation inside the transaction that does the delete.

    `confirmation` is (conversation_id, token) or (conversation_id, token,
    scope); token None is the user's press on the card (clear_cards.confirm),
    which needs no code. A given scope must match the stored one exactly, so
    the confirming call picks a card but cannot widen it. Returns the scope
    stored with it ("" for everything, an item id for a single delete)."""
    conversation_id, token, *rest = confirmation
    scope = rest[0] if rest else None
    where = """user_id = ? AND conversation_id = ? AND action = ? AND expires_at > ?
               {} {}""".format("" if token is None else "AND token_hash = ?",
                               "" if scope is None else "AND scope = ?")
    match = (user_id, conversation_id, action, int(time.time()),
             *([] if token is None else [_hash_token(token)]),
             *([] if scope is None else [scope]))
    row = conn.execute(f"SELECT scope FROM pending_confirmations WHERE {where}",
                       match).fetchone()
    used = conn.execute(f"DELETE FROM pending_confirmations WHERE {where}", match)
    if row is None or used.rowcount != 1:
        raise ConfirmationInvalid("This confirmation is no longer valid.")
    return row["scope"]


def clear_notes_in_transaction(conn, user_id: int) -> dict:
    if conn is None:
        return {"deleted_count": clear_notes(user_id)}
    from backend.service import text_items

    return {"deleted_count": text_items.clear_in_transaction(conn, text_items.NOTE, user_id)}


def clear_notes_idempotent(
    user_id: int,
    idempotency_key: str,
    *,
    confirmation: tuple[int, str] | None = None,
) -> dict:
    # Clearing has no payload beyond the owner scope. The stored count prevents
    # a timeout retry from reporting a second deletion as 0 instead of 1.
    if confirmation is not None and not idempotency_key:
        raise ValueError("A confirmed clear needs an idempotency key.")

    def execute(conn) -> dict:
        if confirmation is not None:
            _consume_confirmation(conn, user_id, "clear_notes", confirmation)
        return clear_notes_in_transaction(conn, user_id)

    return run_idempotent_request(
        user_id, idempotency_key, "clear_notes", {}, execute,
    )


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
def _timezone_info(timezone_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise InvalidInput("Timezone must be a valid IANA timezone.") from exc


_WEEKDAYS = {
    name: index
    for index, names in enumerate((
        ("monday", "mon"), ("tuesday", "tue", "tues"), ("wednesday", "wed"),
        ("thursday", "thu", "thur", "thurs"), ("friday", "fri"),
        ("saturday", "sat"), ("sunday", "sun"),
    ))
    for name in names
}
_DAY_WORD = r"today|tomorrow|(?:(?:on|this|next)\s+)?(?:" + "|".join(_WEEKDAYS) + ")"
_DEADLINE_HELP = (
    'Deadline must be "today", "tomorrow" or a weekday ("sunday", "next friday"), '
    'optionally followed by " at 3 PM", or ISO 8601 such as 2026-12-01 or 2026-12-01T09:00.'
)


def _relative_day(word: str, today: date) -> date:
    """today, tomorrow, or a weekday: the next one coming (today counts,
    except after "next")."""
    word = " ".join(word.lower().split())
    if word == "today":
        return today
    if word == "tomorrow":
        return today + timedelta(days=1)
    prefix, _, name = word.rpartition(" ")
    ahead = (_WEEKDAYS[name] - today.weekday()) % 7
    if prefix == "next" and ahead == 0:
        ahead = 7
    return today + timedelta(days=ahead)


def _parse_due_at(due_at_local: str, timezone_name: str) -> int:
    if not isinstance(due_at_local, str) or not due_at_local.strip():
        raise InvalidInput(
            "Deadline must be an ISO 8601 date or datetime."
        )

    value = due_at_local.strip()
    zone = _timezone_info(timezone_name)

    try:
        relative = re.fullmatch(
            rf"({_DAY_WORD})(?:\s+at\s+(\d{{1,2}}(?::\d{{2}})?\s*[AaPp][Mm]|\d{{1,2}}:\d{{2}}))?",
            value,
            re.IGNORECASE,
        )

        if relative:
            target_date = _relative_day(relative.group(1), datetime.now(zone).date())

            time_text = relative.group(2)

            if time_text:
                normalized = time_text.upper().replace(" ", "")

                formats = ("%I:%M%p", "%I%p", "%H:%M")
                parsed_time = None

                for time_format in formats:
                    try:
                        parsed_time = datetime.strptime(
                            normalized,
                            time_format
                        ).time()
                        break
                    except ValueError:
                        continue

                if parsed_time is None:
                    raise ValueError("Invalid local deadline time.")

                local = datetime.combine(
                    target_date,
                    parsed_time
                )

            else:
                local = datetime.combine(
                    target_date,
                    datetime_time(hour=9)
                )

        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            local = datetime.combine(
                date.fromisoformat(value),
                datetime_time(hour=9)
            )

        else:
            local = datetime.fromisoformat(value)

    except ValueError as exc:
        raise InvalidInput(_DEADLINE_HELP) from exc

    if local.tzinfo is None:
        localized = local.replace(tzinfo=zone)

        round_trip = (
            localized.astimezone(dt_timezone.utc)
            .astimezone(zone)
            .replace(tzinfo=None)
        )

        if round_trip != local:
            raise InvalidInput(
                "Deadline falls in a nonexistent local time."
            )

    else:
        localized = local

    return int(
        localized.astimezone(dt_timezone.utc).timestamp()
    )

def _format_due_at(due_at_utc: int | None) -> str:
    if due_at_utc is None:
        return ""
    return (
        datetime.fromtimestamp(due_at_utc, dt_timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _schedule_task_reminder(
    conn,
    task_id: int,
    user_id: int,
    due_at_utc: int | None,
) -> None:
    if due_at_utc is None:
        conn.execute("DELETE FROM task_reminders WHERE task_id = ?", (task_id,))
        return
    scheduled_at = due_at_utc - 15 * 60
    existing = conn.execute(
        "SELECT scheduled_at FROM task_reminders WHERE task_id = ?",
        (task_id,),
    ).fetchone()
    if existing is not None and existing["scheduled_at"] == scheduled_at:
        return
    status = "pending" if due_at_utc > int(time.time()) else "expired"
    conn.execute(
        """INSERT INTO task_reminders
               (task_id, user_id, scheduled_at, status, next_attempt_at,
                attempts, lease_owner, lease_until, last_error, sent_at)
           VALUES (?, ?, ?, ?, 0, 0, NULL, 0, NULL, NULL)
           ON CONFLICT(task_id) DO UPDATE SET
               user_id = excluded.user_id,
               scheduled_at = excluded.scheduled_at,
               status = excluded.status,
               next_attempt_at = 0,
               attempts = 0,
               lease_owner = NULL,
               lease_until = 0,
               last_error = NULL,
               sent_at = NULL""",
        (task_id, user_id, scheduled_at, status),
    )


def get_user_timezone(user_id: int) -> str:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT timezone FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        return (row["timezone"] if row else None) or "UTC"
    finally:
        conn.close()


def set_user_timezone(user_id: int, timezone_name: str) -> bool:
    _timezone_info(timezone_name)
    conn = get_connection()
    try:
        with conn:
            updated = conn.execute(
                "UPDATE users SET timezone = ? WHERE id = ?",
                (timezone_name, user_id),
            )
            if not updated.rowcount:
                return False
            legacy_tasks = conn.execute(
                """SELECT id, due_date, completed
                     FROM tasks
                    WHERE user_id = ? AND due_at_utc IS NULL
                      AND due_date IS NOT NULL""",
                (user_id,),
            ).fetchall()
            for task in legacy_tasks:
                value = task["due_date"]
                if not value or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    continue
                try:
                    due_at_utc = _parse_due_at(value, timezone_name)
                except ValueError:
                    continue
                conn.execute(
                    """UPDATE tasks
                          SET due_at_utc = ?, timezone = ?, due_date = NULL
                        WHERE id = ? AND user_id = ?""",
                    (due_at_utc, timezone_name, task["id"], user_id),
                )
                drop_reply_changes(conn, user_id, "task", task["id"])
                if not task["completed"]:
                    _schedule_task_reminder(
                        conn, task["id"], user_id, due_at_utc
                    )
            return True
    finally:
        conn.close()


def _task_from_row(row) -> dict:
    return {
        "id": row["id"],
        "title": row["title"],
        "due_at_utc": _format_due_at(row["due_at_utc"]),
        "timezone": row["timezone"] or "UTC",
        "legacy_due_date": row["due_date"] or "",
        "completed": bool(row["completed"]),
        "created_at": row["created_at"],
    }


def create_task(user_id: int, title: str, due_at_local: str = "") -> int:
    """Create a task and queue its deadline reminder, if it has a deadline."""
    conn = get_connection()
    try:
        with conn:
            return create_task_in_transaction(
                conn, user_id, title, due_at_local
            )["id"]
    finally:
        conn.close()


def create_task_request(user_id: int, title: str, due_at_local: str) -> tuple:
    """(operation, payload, execute) of a create_task, for an idempotent runner."""
    return (
        "create_task",
        {"title": title, "due_at_local": due_at_local},
        lambda conn: create_task_in_transaction(conn, user_id, title, due_at_local),
    )


def create_task_idempotent(
    user_id: int,
    title: str,
    due_at_local: str,
    idempotency_key: str,
) -> dict:
    operation, payload, execute = create_task_request(user_id, title, due_at_local)
    return run_idempotent_request(user_id, idempotency_key, operation, payload, execute)


def create_task_in_transaction(
    conn,
    user_id: int,
    title: str,
    due_at_local: str,
) -> dict:
    if conn is None:
        task_id = create_task(user_id, title, due_at_local)
        return {
            "id": task_id,
            "title": title,
            "due_at_utc": "",
            "timezone": "UTC",
            "legacy_due_date": "",
            "completed": False,
            "created_at": "",
        }
    user = conn.execute(
        "SELECT timezone FROM users WHERE id = ?", (user_id,)
    ).fetchone()
    if user is None:
        raise ValueError("User does not exist.")
    timezone_name = user["timezone"] or "UTC"
    due_at_utc = (
        _parse_due_at(due_at_local, timezone_name) if due_at_local else None
    )
    cur = conn.execute(
        """INSERT INTO tasks (user_id, title, due_at_utc, timezone)
           VALUES (?, ?, ?, ?)""",
        (user_id, title, due_at_utc, timezone_name),
    )
    task_id = cur.lastrowid
    _schedule_task_reminder(conn, task_id, user_id, due_at_utc)
    row = conn.execute(
        "SELECT * FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    return _task_from_row(row)


MAX_TASK_TITLE = 200


def edit_task_in_transaction(
    conn, user_id: int, task_id: int, title: str | None, due_at_local: str | None,
    expected: dict | None = None,
) -> dict:
    """Change a task's title and/or deadline; None keeps that part as it is.

    An empty deadline clears it. A done task gets no reminder until reopened.
    `expected` (an Undo's) refuses the write unless the task still holds it
    (`check_expected`).
    """
    if conn is None:
        conn = get_connection()
        try:
            with conn:
                return edit_task_in_transaction(
                    conn, user_id, task_id, title, due_at_local, expected)
        finally:
            conn.close()
    if title is not None:
        title = title.strip()
        if not title:
            raise InvalidInput("Task title cannot be blank.")
        if len(title) > MAX_TASK_TITLE:
            raise InvalidInput(f"Task title can have at most {MAX_TASK_TITLE} characters.")
    task = conn.execute(
        "SELECT * FROM tasks WHERE id = ? AND user_id = ?",
        (task_id, user_id),
    ).fetchone()
    if task is None:
        return {"found": False}
    old = _task_from_row(task)
    check_expected("create_task", expected, old)
    before = {key: old[key] for key in ("title", "due_at_utc", "legacy_due_date", "timezone")}
    drop_reply_changes(conn, user_id, "task", task_id)
    if title is not None:
        conn.execute(
            "UPDATE tasks SET title = ? WHERE id = ? AND user_id = ?",
            (title, task_id, user_id),
        )
    if due_at_local is not None:
        user = conn.execute(
            "SELECT timezone FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        timezone_name = user["timezone"] or "UTC"
        due_at_utc = (
            _parse_due_at(due_at_local, timezone_name) if due_at_local else None
        )
        conn.execute(
            """UPDATE tasks
                  SET due_at_utc = ?, timezone = ?, due_date = NULL
                WHERE id = ? AND user_id = ?""",
            (due_at_utc, timezone_name, task_id, user_id),
        )
        _schedule_task_reminder(
            conn,
            task_id,
            user_id,
            None if task["completed"] else due_at_utc,
        )
    row = conn.execute(
        "SELECT * FROM tasks WHERE id = ? AND user_id = ?",
        (task_id, user_id),
    ).fetchone()
    # `before` is what the task was, for an undo card.
    return {"found": True, **_task_from_row(row), "before": before}


def edit_task_idempotent(
    user_id: int,
    task_id: int,
    title: str | None,
    due_at_local: str | None,
    idempotency_key: str,
    expected: dict | None = None,
) -> dict:
    """The user's own edit from the sidebar (UpdateTask). The last write wins,
    unless an Undo sends `expected` (compare-and-set, `check_expected`)."""
    payload = {"task_id": task_id, "title": title, "due_at_local": due_at_local}
    if expected is not None:
        payload["expected"] = expected
    return run_idempotent_request(
        user_id,
        idempotency_key,
        "edit_task",
        payload,
        lambda conn: edit_task_in_transaction(
            conn, user_id, task_id, title, due_at_local, expected),
    )


def update_task_deadline_in_transaction(
    conn, user_id: int, task_id: int, due_at_local: str
) -> dict:
    return edit_task_in_transaction(conn, user_id, task_id, None, due_at_local)


def update_task_deadline(user_id: int, task_id: int, due_at_local: str) -> dict:
    conn = get_connection()
    try:
        with conn:
            return update_task_deadline_in_transaction(
                conn, user_id, task_id, due_at_local
            )
    finally:
        conn.close()


def update_task_deadline_idempotent(
    user_id: int,
    task_id: int,
    due_at_local: str,
    idempotency_key: str,
) -> dict:
    return run_idempotent_request(
        user_id,
        idempotency_key,
        "update_task",
        {"task_id": task_id, "due_at_local": due_at_local},
        lambda conn: update_task_deadline_in_transaction(
            conn, user_id, task_id, due_at_local
        ),
    )


def get_tasks(user_id: int) -> list[dict]:
    """Return all tasks, incomplete first, then by id."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT id, title, due_at_utc, timezone, due_date,
                      completed, created_at
                 FROM tasks
                WHERE user_id = ?
                ORDER BY completed ASC, id ASC""",
            (user_id,),
        ).fetchall()
        return [_task_from_row(row) for row in rows]
    finally:
        conn.close()


def complete_task(user_id: int, task_id: int) -> bool:
    """Mark a task complete. Returns True if a row was updated, False if not found."""
    conn = get_connection()
    try:
        with conn:
            cur = conn.execute(
                "UPDATE tasks SET completed = 1 WHERE id = ? AND user_id = ?",
                (task_id, user_id),
            )
            drop_reply_changes(conn, user_id, "task", task_id)
            if cur.rowcount:
                conn.execute(
                    """UPDATE task_reminders
                          SET status = 'cancelled', lease_owner = NULL,
                              lease_until = 0
                        WHERE task_id = ? AND status IN ('pending', 'sending')""",
                    (task_id,),
                )
            return cur.rowcount > 0
    finally:
        conn.close()


def complete_task_idempotent(
    user_id: int,
    task_id: int,
    idempotency_key: str,
) -> dict:
    def execute(conn) -> dict:
        if conn is None:
            return {"success": complete_task(user_id, task_id)}
        updated = conn.execute(
            "UPDATE tasks SET completed = 1 WHERE id = ? AND user_id = ?",
            (task_id, user_id),
        )
        drop_reply_changes(conn, user_id, "task", task_id)
        if updated.rowcount:
            conn.execute(
                """UPDATE task_reminders
                      SET status = 'cancelled', lease_owner = NULL,
                          lease_until = 0
                    WHERE task_id = ? AND status IN ('pending', 'sending')""",
                (task_id,),
            )
        return {"success": updated.rowcount > 0}

    return run_idempotent_request(
        user_id,
        idempotency_key,
        "complete_task",
        {"task_id": task_id},
        execute,
    )


def reopen_task_in_transaction(conn, user_id: int, task_id: int) -> dict:
    """Mark a done task open again (the user's undo from the sidebar).

    Completing cancelled its reminder, so a reminder still ahead is queued
    again. A reminder already sent stays sent, and one whose deadline has
    passed is stored as expired, so reopening never sends a late reminder.
    """
    if conn is None:
        conn = get_connection()
        try:
            with conn:
                return reopen_task_in_transaction(conn, user_id, task_id)
        finally:
            conn.close()
    task = conn.execute(
        "SELECT due_at_utc FROM tasks WHERE id = ? AND user_id = ?",
        (task_id, user_id),
    ).fetchone()
    if task is None:
        return {"success": False}
    conn.execute(
        "UPDATE tasks SET completed = 0 WHERE id = ? AND user_id = ?",
        (task_id, user_id),
    )
    drop_reply_changes(conn, user_id, "task", task_id)
    reminder = conn.execute(
        "SELECT status FROM task_reminders WHERE task_id = ?", (task_id,)
    ).fetchone()
    if task["due_at_utc"] is not None and (
        reminder is None or reminder["status"] == "cancelled"
    ):
        # _schedule_task_reminder keeps a row whose time is unchanged, so drop
        # the cancelled one first.
        conn.execute("DELETE FROM task_reminders WHERE task_id = ?", (task_id,))
        _schedule_task_reminder(conn, task_id, user_id, task["due_at_utc"])
    return {"success": True}


def reopen_task_idempotent(user_id: int, task_id: int, idempotency_key: str) -> dict:
    return run_idempotent_request(
        user_id,
        idempotency_key,
        "reopen_task",
        {"task_id": task_id},
        lambda conn: reopen_task_in_transaction(conn, user_id, task_id),
    )


def open_task_title(user_id: int, task_id: int) -> str | None:
    """The title of one of the user's tasks that is not done yet, or None."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT title FROM tasks WHERE id = ? AND user_id = ? AND completed = 0",
            (task_id, user_id),
        ).fetchone()
    finally:
        conn.close()
    return row["title"] if row else None


def task_title(user_id: int, task_id: int) -> str | None:
    """The title of one of the user's tasks, or None if there is no such task."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT title FROM tasks WHERE id = ? AND user_id = ?", (task_id, user_id)
        ).fetchone()
    finally:
        conn.close()
    return row["title"] if row else None


def delete_task(user_id: int, task_id: int) -> bool:
    """Delete one task. Returns False if it does not exist or is not the user's."""
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "DELETE FROM task_reminders WHERE task_id = ? AND user_id = ?",
                (task_id, user_id),
            )
            cur = conn.execute(
                "DELETE FROM tasks WHERE id = ? AND user_id = ?",
                (task_id, user_id),
            )
            _forget_stored_text(conn, user_id, TASK_WRITES, task_id)
            drop_reply_changes(conn, user_id, "task", task_id)
            return cur.rowcount > 0
    finally:
        conn.close()


def delete_task_in_transaction(conn, user_id: int, task_id: int) -> dict:
    conn.execute(
        "DELETE FROM task_reminders WHERE task_id = ? AND user_id = ?",
        (task_id, user_id),
    )
    deleted = conn.execute(
        "DELETE FROM tasks WHERE id = ? AND user_id = ?",
        (task_id, user_id),
    ).rowcount
    _forget_stored_text(conn, user_id, TASK_WRITES, task_id)
    drop_reply_changes(conn, user_id, "task", task_id)
    return {"success": deleted > 0}


def delete_task_idempotent(
    user_id: int,
    task_id: int,
    idempotency_key: str,
) -> dict:
    def execute(conn) -> dict:
        if conn is None:
            return {"success": delete_task(user_id, task_id)}
        return delete_task_in_transaction(conn, user_id, task_id)

    return run_idempotent_request(
        user_id,
        idempotency_key,
        "delete_task",
        {"task_id": task_id},
        execute,
    )


def clear_tasks(user_id: int) -> int:
    """Delete every task owned by the user and return how many were deleted."""
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "DELETE FROM task_reminders WHERE user_id = ?", (user_id,)
            )
            deleted = conn.execute(
                "DELETE FROM tasks WHERE user_id = ?", (user_id,)
            ).rowcount
            _forget_stored_text(conn, user_id, TASK_WRITES)
            drop_reply_changes(conn, user_id, "task")
            return deleted
    finally:
        conn.close()


def clear_tasks_idempotent(
    user_id: int,
    idempotency_key: str,
    *,
    confirmation: tuple[int, str] | None = None,
) -> dict:
    # The stored count stops a timeout retry from reporting 0 on the second call.
    if confirmation is not None and not idempotency_key:
        raise ValueError("A confirmed clear needs an idempotency key.")

    def execute(conn) -> dict:
        if confirmation is not None:
            _consume_confirmation(conn, user_id, "clear_tasks", confirmation)
        if conn is None:
            return {"deleted_count": clear_tasks(user_id)}
        conn.execute(
            "DELETE FROM task_reminders WHERE user_id = ?", (user_id,)
        )
        deleted = conn.execute(
            "DELETE FROM tasks WHERE user_id = ?", (user_id,)
        ).rowcount
        _forget_stored_text(conn, user_id, TASK_WRITES)
        drop_reply_changes(conn, user_id, "task")
        return {"deleted_count": deleted}

    return run_idempotent_request(
        user_id, idempotency_key, "clear_tasks", {}, execute,
    )


def save_push_subscription(
    user_id: int, endpoint: str, p256dh: str, auth: str
) -> None:
    parsed = urlsplit(endpoint)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    allowed_host = (
        hostname == "fcm.googleapis.com"
        or hostname.endswith(".fcm.googleapis.com")
        or hostname == "push.services.mozilla.com"
        or hostname.endswith(".push.services.mozilla.com")
        or hostname == "web.push.apple.com"
        or hostname.endswith(".notify.windows.com")
    )
    try:
        valid_port = parsed.port in (None, 443)
    except ValueError:
        valid_port = False
    if (
        parsed.scheme != "https"
        or not allowed_host
        or not valid_port
        or parsed.username is not None
        or parsed.password is not None
        or not parsed.path
    ):
        raise InvalidInput("Push endpoint must be a supported HTTPS push service.")
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """INSERT INTO push_subscriptions
                       (user_id, endpoint, p256dh, auth)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(endpoint) DO UPDATE SET
                       user_id = excluded.user_id,
                       p256dh = excluded.p256dh,
                       auth = excluded.auth""",
                (user_id, endpoint, p256dh, auth),
            )
    finally:
        conn.close()


def get_push_subscriptions(user_id: int) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT endpoint, p256dh, auth
                 FROM push_subscriptions
                WHERE user_id = ?""",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def delete_push_subscription(user_id: int, endpoint: str) -> bool:
    conn = get_connection()
    try:
        with conn:
            deleted = conn.execute(
                "DELETE FROM push_subscriptions WHERE user_id = ? AND endpoint = ?",
                (user_id, endpoint),
            )
            return deleted.rowcount > 0
    finally:
        conn.close()


def delete_push_subscription_by_endpoint(user_id: int, endpoint: str) -> bool:
    conn = get_connection()
    try:
        with conn:
            deleted = conn.execute(
                "DELETE FROM push_subscriptions WHERE user_id = ? AND endpoint = ?",
                (user_id, endpoint),
            )
            return deleted.rowcount > 0
    finally:
        conn.close()


def claim_due_task_reminders(
    limit: int = 20,
    lease_owner: str = "",
) -> list[dict]:
    if not 1 <= limit <= 100:
        raise ValueError("Reminder batch size must be between 1 and 100.")
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            conn.execute(
                """UPDATE task_reminders
                      SET status = CASE
                              WHEN EXISTS (
                                  SELECT 1 FROM tasks
                                   WHERE tasks.id = task_reminders.task_id
                                     AND tasks.completed = 1
                              ) THEN 'cancelled'
                              ELSE 'expired'
                          END,
                          lease_owner = NULL, lease_until = 0
                    WHERE status IN ('pending', 'sending')
                      AND EXISTS (
                          SELECT 1 FROM tasks
                           WHERE tasks.id = task_reminders.task_id
                             AND (tasks.completed = 1 OR tasks.due_at_utc <= ?)
                      )""",
                (now,),
            )
            conn.execute(
                """UPDATE task_reminders
                      SET status = 'pending', lease_owner = NULL, lease_until = 0
                    WHERE status = 'sending' AND lease_until <= ?
                      AND EXISTS (
                          SELECT 1 FROM tasks
                           WHERE tasks.id = task_reminders.task_id
                             AND tasks.completed = 0
                             AND tasks.due_at_utc > ?
                      )""",
                (now, now),
            )
            rows = conn.execute(
                """SELECT r.task_id, r.user_id, r.scheduled_at, t.title,
                          t.due_at_utc, t.timezone
                     FROM task_reminders AS r
                     JOIN tasks AS t
                       ON t.id = r.task_id AND t.user_id = r.user_id
                    WHERE r.status = 'pending'
                      AND r.scheduled_at <= ?
                      AND r.next_attempt_at <= ?
                      AND t.completed = 0
                      AND t.due_at_utc > ?
                    ORDER BY r.scheduled_at, r.task_id
                    LIMIT ?""",
                (now, now, now, limit),
            ).fetchall()
            if lease_owner:
                conn.executemany(
                    """UPDATE task_reminders
                          SET status = 'sending', lease_owner = ?, lease_until = ?
                        WHERE task_id = ? AND status = 'pending'""",
                    [
                        (lease_owner, now + 120, row["task_id"])
                        for row in rows
                    ],
                )
            return [dict(row) for row in rows]
    finally:
        conn.close()


def mark_task_reminder_sent(task_id: int, lease_owner: str) -> bool:
    conn = get_connection()
    try:
        with conn:
            updated = conn.execute(
                """UPDATE task_reminders
                      SET status = 'sent', sent_at = ?, lease_owner = NULL,
                          lease_until = 0, last_error = NULL
                    WHERE task_id = ? AND status = 'sending'
                      AND lease_owner = ?""",
                (int(time.time()), task_id, lease_owner),
            )
            return updated.rowcount > 0
    finally:
        conn.close()


def task_reminder_is_sendable(task_id: int, lease_owner: str) -> bool:
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT t.due_at_utc, t.completed
                 FROM task_reminders AS r
                 JOIN tasks AS t ON t.id = r.task_id
                WHERE r.task_id = ? AND r.status = 'sending'
                  AND r.lease_owner = ?""",
            (task_id, lease_owner),
        ).fetchone()
        return bool(
            row
            and not row["completed"]
            and row["due_at_utc"] > int(time.time())
        )
    finally:
        conn.close()


def record_task_reminder_failure(
    task_id: int, lease_owner: str, error: str
) -> None:
    conn = get_connection()
    try:
        with conn:
            now = int(time.time())
            row = conn.execute(
                """SELECT r.attempts, t.due_at_utc, t.completed
                     FROM task_reminders AS r
                     JOIN tasks AS t ON t.id = r.task_id
                    WHERE r.task_id = ? AND r.lease_owner = ?
                      AND r.status = 'sending'""",
                (task_id, lease_owner),
            ).fetchone()
            if row is None:
                return
            status = (
                "cancelled"
                if row["completed"]
                else "expired"
                if row["due_at_utc"] <= now
                else "pending"
            )
            attempts = row["attempts"] + 1
            retry_delay = min(300, 2 ** min(attempts, 8))
            conn.execute(
                """UPDATE task_reminders
                      SET status = ?, attempts = ?, next_attempt_at = ?,
                          last_error = ?, lease_owner = NULL, lease_until = 0
                    WHERE task_id = ? AND lease_owner = ?""",
                (
                    status,
                    attempts,
                    now + retry_delay,
                    error[:500],
                    task_id,
                    lease_owner,
                ),
            )
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Web search quota
# --------------------------------------------------------------------------- #
WEB_SEARCH_KEEP_SECONDS = 40 * 86_400  # longer than any month


def reserve_web_search(
    user_id: int,
    daily_limit: int,
    monthly_limit: int,
    now: int | None = None,
    user_monthly_limit: int = 100,
) -> bool:
    """Count one search attempt if every cap allows it (UTC day and month):
    the user's day and month, and everyone's month."""
    now = int(time.time()) if now is None else now
    day_start = now - now % 86_400
    month = time.gmtime(now)
    month_start = day_start - (month.tm_mday - 1) * 86_400
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")  # count and insert cannot interleave
            conn.execute(
                "DELETE FROM web_searches WHERE created_at < ?",
                (now - WEB_SEARCH_KEEP_SECONDS,),
            )
            today = conn.execute(
                "SELECT COUNT(*) FROM web_searches WHERE user_id = ? AND created_at >= ?",
                (user_id, day_start),
            ).fetchone()[0]
            this_month = conn.execute(
                "SELECT COUNT(*) FROM web_searches WHERE created_at >= ?", (month_start,)
            ).fetchone()[0]
            own_month = conn.execute(
                "SELECT COUNT(*) FROM web_searches WHERE user_id = ? AND created_at >= ?",
                (user_id, month_start),
            ).fetchone()[0]
            if (today >= daily_limit or own_month >= user_monthly_limit
                    or this_month >= monthly_limit):
                return False
            conn.execute(
                "INSERT INTO web_searches (user_id, created_at) VALUES (?, ?)",
                (user_id, now),
            )
            return True
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Password hashing
# --------------------------------------------------------------------------- #
# scrypt cost parameters. n=2**14, r=8 uses ~16 MB of RAM per hash.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1


def hash_password(password: str) -> str:
    """Salted, deliberately slow hash. Format: scrypt$n$r$p$salt$hash (hex)."""
    salt = os.urandom(16)  # unique per hash: same password -> different result
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt_hex, hash_hex = stored.split("$")
        digest = hashlib.scrypt(
            password.encode(),
            salt=bytes.fromhex(salt_hex),
            n=int(n), r=int(r), p=int(p),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, bytes.fromhex(hash_hex))  # constant-time

# --------------------------------------------------------------------------- #
# Users
# --------------------------------------------------------------------------- #
class UsernameTaken(InvalidInput):
    pass


_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,32}$")
_MIN_PASSWORD, _MAX_PASSWORD = 8, 128  # the max stops huge-password CPU abuse

# Burns the same CPU time when the username doesn't exist, so response timing
# can't be used to discover valid usernames.
_DUMMY_HASH = hash_password("dummy-password-for-timing")


def register_user(username: str, password: str) -> int:
    """Create a user and return its id. Raises ValueError / UsernameTaken."""
    if not _USERNAME_RE.match(username):
        raise InvalidInput("Username must be 3-32 chars: letters, digits, underscore.")
    if not _MIN_PASSWORD <= len(password) <= _MAX_PASSWORD:
        raise InvalidInput(
            f"Password must be {_MIN_PASSWORD}-{_MAX_PASSWORD} characters."
        )
    conn = get_connection()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, hash_password(password)),
            )
        return cur.lastrowid
    except sqlite3.IntegrityError as exc: # two simultaneous sign-ups both pass the check
        raise UsernameTaken("Username already taken.") from exc
    finally:
        conn.close()


def authenticate(username: str, password: str) -> int | None:
    """Return the user id if the credentials are right, else None."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id, password_hash FROM users WHERE username = ?", (username,)
        ).fetchone()
    finally:
        conn.close()
    if row is None: # kill time to make somone trying to guess our username
        verify_password(password, _DUMMY_HASH)  # equalize timing
        return None
    return row["id"] if verify_password(password, row["password_hash"]) else None

# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
# A session ends after this long without activity (any authenticated RPC)...
SESSION_TTL_SECONDS = 15 * 60
# ...and this long after login, however active it is. Keep in step with the
# web app's cookie lifetime (SESSION_MAX_AGE in backend/orchestrator/auth.py).
SESSION_MAX_LIFETIME_SECONDS = 7 * 24 * 3600
# Activity moves the end forward at most this often, to spare database writes.
SESSION_TOUCH_INTERVAL_SECONDS = 60


def _hash_token(token: str) -> str:
    """Store only a hash, so a leaked DB file does not leak usable sessions."""
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: int, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Create a session for a user. The raw token is returned ONCE."""
    token = secrets.token_urlsafe(32)  # 256 bits of randomness
    now = int(time.time())
    conn = get_connection()
    try:
        with conn:
            _purge_expired(conn)
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at)"
                " VALUES (?, ?, ?, ?)",
                (_hash_token(token), user_id, now, now + ttl_seconds),
            )
    finally:
        conn.close()
    return token


_LIVE_SESSION = "s.token_hash = ? AND s.expires_at > ? AND s.created_at > ?"


def _live_session_args(token: str, now: int) -> tuple:
    return (_hash_token(token), now, now - SESSION_MAX_LIFETIME_SECONDS)


def get_session_user(token: str) -> int | None:
    """The user_id for a live token, else None. This is activity: the session's
    idle limit starts again (at most once a minute, never past its lifetime)."""
    if not token:
        return None
    now = int(time.time())
    conn = get_connection()
    try:
        row = conn.execute(
            f"SELECT s.user_id, s.created_at, s.expires_at FROM sessions AS s WHERE {_LIVE_SESSION}",
            _live_session_args(token, now),
        ).fetchone()
        if row is None:
            return None
        new_end = min(now + SESSION_TTL_SECONDS,
                      row["created_at"] + SESSION_MAX_LIFETIME_SECONDS)
        if new_end - row["expires_at"] >= SESSION_TOUCH_INTERVAL_SECONDS:
            with conn:
                conn.execute(
                    "UPDATE sessions SET expires_at = ? WHERE token_hash = ? AND expires_at < ?",
                    (new_end, _hash_token(token), new_end),
                )
        return row["user_id"]
    finally:
        conn.close()


def get_session_identity(token: str) -> tuple[int, str] | None:
    """(user_id, username) for a live token, in one lookup.

    Only a check, not activity: the socket's per-frame check and /api/me use it,
    so an open but idle tab does not keep its session alive."""
    if not token:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            f"""SELECT u.id, u.username
                 FROM sessions AS s
                 JOIN users AS u ON u.id = s.user_id
                WHERE {_LIVE_SESSION}""",
            _live_session_args(token, int(time.time())),
        ).fetchone()
    finally:
        conn.close()
    return (row["id"], row["username"]) if row else None


def delete_session(token: str) -> None:
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),)
            )
    finally:
        conn.close()
