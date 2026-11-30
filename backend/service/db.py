"""SQLite persistence for accounts and user-owned application data."""

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import struct
import tempfile
import threading
import time
from contextlib import contextmanager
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
from backend.conversation_chunks import (
    chunk_conversation,
    conversation_snapshot_hash,
)
from backend.service import note_vector_index, search_text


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


# --------------------------------------------------------------------------- #
# Qdrant writes stay outside SQLite write transactions
# --------------------------------------------------------------------------- #
# SQLite has one writer at a time and others wait at most busy_timeout (5 s).
# A slow Qdrant call made while holding the write lock would make unrelated
# writes, such as saving a chat reply, fail with "database is locked".
_vector_writes = threading.local()


@contextmanager
def vector_deletes_after_commit():
    """Send the Qdrant deletes planned inside this block once it succeeds.

    Use it as a decorator on a function that owns a write transaction, so the
    commit has happened by the time the deletes are sent. A rolled-back write
    sends none. Nested blocks join the outermost one.
    """
    if getattr(_vector_writes, "pending", None) is not None:
        yield
        return
    _vector_writes.pending = []
    try:
        yield
        pending = _vector_writes.pending
    finally:
        _vector_writes.pending = None
    for collection, point_ids in pending:
        note_vector_index.delete_points(collection, point_ids)


def delete_vectors_after_commit(collection: str, point_ids) -> None:
    """Plan a Qdrant delete for when the current write has committed."""
    pending = getattr(_vector_writes, "pending", None)
    if pending is None:
        raise RuntimeError(
            "Vector deletes must be planned inside vector_deletes_after_commit()."
        )
    pending.append((collection, list(point_ids)))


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
    conn.execute(f'ALTER TABLE "{table}" RENAME TO "{legacy_table}"')


def _queue_note_embedding(
    conn,
    note_id: int,
    user_id: int,
    title: str,
    content: str,
    *,
    reset_attempts: bool = True,
) -> None:
    model = embedding_model()
    content_hash = note_content_hash(title, content)
    # A persistent dedupe key makes worker restarts and duplicate queue calls
    # converge on the same note/model/content combination.
    conn.execute(
        """INSERT OR IGNORE INTO note_embedding_dedupe
               (note_id, content_hash, model)
           VALUES (?, ?, ?)""",
        (note_id, content_hash, model),
    )
    if reset_attempts:
        conn.execute(
            """INSERT INTO note_embedding_jobs (note_id, user_id)
               VALUES (?, ?)
               ON CONFLICT(note_id) DO UPDATE SET
                   user_id = excluded.user_id,
                   attempts = 0,
                   next_attempt_at = 0,
                   last_error = NULL""",
            (note_id, user_id),
        )
    else:
        conn.execute(
            """INSERT OR IGNORE INTO note_embedding_jobs (note_id, user_id)
               VALUES (?, ?)""",
            (note_id, user_id),
        )


def _queue_conversation_embedding(conn, user_id: int, conversation_id: int) -> None:
    conn.execute(
        """INSERT INTO conversation_embedding_jobs (conversation_id, user_id)
           VALUES (?, ?)
           ON CONFLICT(conversation_id) DO UPDATE SET
               user_id = excluded.user_id,
               attempts = 0,
               next_attempt_at = 0,
               last_error = NULL,
               lease_owner = NULL,
               lease_until = 0""",
        (conversation_id, user_id),
    )


def _delete_conversation_embedding_index(conn, conversation_id: int) -> None:
    rows = conn.execute(
        """SELECT chunk_id, collection FROM conversation_embedding_index
             WHERE conversation_id = ?""",
        (conversation_id,),
    ).fetchall()
    by_collection: dict[str, list[str]] = {}
    for row in rows:
        by_collection.setdefault(row["collection"], []).append(row["chunk_id"])
    conn.execute(
        "DELETE FROM conversation_embedding_index WHERE conversation_id = ?",
        (conversation_id,),
    )
    for collection, chunk_ids in by_collection.items():
        delete_vectors_after_commit(collection, chunk_ids)


def _reconcile_conversation_embedding_jobs(conn) -> None:
    # Existing chats are backfilled on startup. The worker skips unchanged
    # chunks, so this also safely repairs interrupted or partially-built indexes.
    rows = conn.execute(
        "SELECT conversation_id, user_id FROM conversations"
    ).fetchall()
    for row in rows:
        _queue_conversation_embedding(conn, row["user_id"], row["conversation_id"])


def _reconcile_note_embedding_jobs(conn) -> None:
    # Startup reconciliation queues notes whose model or content changed.
    # This also covers notes that existed before the embedding job table.
    rows = conn.execute(
        """SELECT n.id, n.user_id, n.title, n.content,
                  e.model, e.content_hash
             FROM notes AS n
             LEFT JOIN note_embedding_index AS e ON e.note_id = n.id"""
    ).fetchall()
    current_model = embedding_model()
    for row in rows:
        expected_hash = note_content_hash(row["title"], row["content"])
        if (
            row["model"] == current_model
            and row["content_hash"] == expected_hash
        ):
            continue
        _queue_note_embedding(
            conn,
            row["id"],
            row["user_id"],
            row["title"],
            row["content"],
            reset_attempts=False,
        )
    if _table_exists(conn, "note_embeddings_legacy"):
        legacy_rows = conn.execute(
            """SELECT e.note_id, e.user_id, n.title, n.content
                 FROM note_embeddings_legacy AS e
                 JOIN notes AS n ON n.id = e.note_id AND n.user_id = e.user_id"""
        ).fetchall()
        for row in legacy_rows:
            _queue_note_embedding(
                conn,
                row["note_id"],
                row["user_id"],
                row["title"],
                row["content"],
                reset_attempts=False,
            )


@vector_deletes_after_commit()
def init_db():
    conn = get_connection()
    try:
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
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pending_confirmations (
                    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    conversation_id INTEGER NOT NULL,
                    action          TEXT NOT NULL CHECK (action IN ('clear_notes', 'clear_tasks')),
                    token_hash      TEXT NOT NULL,
                    expires_at      INTEGER NOT NULL,
                    PRIMARY KEY (user_id, conversation_id, action),
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id)
                        ON DELETE CASCADE
                )
            """)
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
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_embedding_index (
                    chunk_id          TEXT PRIMARY KEY,
                    conversation_id   INTEGER NOT NULL,
                    user_id           INTEGER NOT NULL,
                    message_start_id  INTEGER NOT NULL,
                    message_end_id    INTEGER NOT NULL,
                    chunk_index       INTEGER NOT NULL,
                    chunk_content     TEXT NOT NULL,
                    model             TEXT NOT NULL,
                    dimensions        INTEGER NOT NULL CHECK (dimensions > 0),
                    collection        TEXT NOT NULL,
                    content_hash      TEXT NOT NULL,
                    updated_at        INTEGER NOT NULL,
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id)
                        ON DELETE CASCADE,
                    UNIQUE (conversation_id, chunk_index)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_embedding_jobs (
                    conversation_id INTEGER PRIMARY KEY
                        REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    user_id          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    attempts         INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at  INTEGER NOT NULL DEFAULT 0,
                    last_error       TEXT,
                    lease_owner      TEXT,
                    lease_until      INTEGER NOT NULL DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS notes (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title      TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Preserve the old SQLite vector table as a migration source. The
            # worker copies its vectors into Qdrant, then removes them from here.
            if _table_exists(conn, "note_embeddings"):
                if _table_exists(conn, "note_embeddings_legacy"):
                    raise RuntimeError(
                        "Cannot migrate note_embeddings: "
                        "note_embeddings_legacy already exists."
                    )
                conn.execute(
                    "ALTER TABLE note_embeddings RENAME TO note_embeddings_legacy"
                )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS note_embedding_index (
                    note_id       INTEGER PRIMARY KEY REFERENCES notes(id) ON DELETE CASCADE,
                    user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    model         TEXT NOT NULL,
                    dimensions    INTEGER NOT NULL CHECK (dimensions > 0),
                    collection    TEXT NOT NULL,
                    content_hash  TEXT NOT NULL,
                    updated_at    INTEGER NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS note_embedding_jobs (
                    note_id         INTEGER PRIMARY KEY REFERENCES notes(id) ON DELETE CASCADE,
                    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    attempts        INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at INTEGER NOT NULL DEFAULT 0,
                    last_error      TEXT,
                    lease_owner     TEXT,
                    lease_until     INTEGER NOT NULL DEFAULT 0
                )
            """)
            job_columns = _table_columns(conn, "note_embedding_jobs")
            if "lease_owner" not in job_columns:
                conn.execute(
                    "ALTER TABLE note_embedding_jobs ADD COLUMN lease_owner TEXT"
                )
            if "lease_until" not in job_columns:
                conn.execute(
                    "ALTER TABLE note_embedding_jobs "
                    "ADD COLUMN lease_until INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS note_embedding_dedupe (
                    note_id       INTEGER NOT NULL,
                    content_hash  TEXT NOT NULL,
                    model         TEXT NOT NULL,
                    PRIMARY KEY (note_id, content_hash, model),
                    FOREIGN KEY (note_id) REFERENCES notes(id) ON DELETE CASCADE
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
                "CREATE INDEX IF NOT EXISTS idx_conversation_embedding_user "
                "ON conversation_embedding_index(user_id, conversation_id, chunk_index)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_embedding_jobs_due "
                "ON conversation_embedding_jobs(next_attempt_at, conversation_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_notes_user "
                "ON notes(user_id, id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_note_embedding_index_user "
                "ON note_embedding_index(user_id, note_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_note_embedding_jobs_due "
                "ON note_embedding_jobs(next_attempt_at, note_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_user_status "
                "ON tasks(user_id, completed, id)"
            )
            from backend.service.memory_store import init_memory_storage

            init_memory_storage(conn)
            _purge_expired(conn)
            _reconcile_note_embedding_jobs(conn)
            _reconcile_conversation_embedding_jobs(conn)
    finally:
        conn.close()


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
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT message_id AS id, conversation_id, user_id, role, content, created_at
                 FROM messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY id""",
            (conversation_id, user_id),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


@vector_deletes_after_commit()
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
            _queue_conversation_embedding(conn, user_id, conversation_id)
            _delete_conversation_embedding_index(conn, conversation_id)
            return True, content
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


# --------------------------------------------------------------------------- #
# Stopped drafts
# --------------------------------------------------------------------------- #
class ReplyStopped(Exception):
    """Stop saved this request as a draft first, so the reply must not replace anything."""


def _request_kind(conn, user_id, conversation_id, request_id) -> str | None:
    """None if the request saved nothing yet, else 'reply' or 'draft'."""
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


def _drop_drafts_for(conn, message_id: int) -> None:
    conn.execute("DELETE FROM stopped_drafts WHERE target_message_id = ?", (message_id,))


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
) -> str:
    """Keep a stopped edit or regeneration without touching any message.

    Returns "saved", "already_completed" (the full reply was committed first) or
    "stale" (the history changed since the reply started). The first save of a
    request wins; repeating it changes nothing, even after the draft is gone.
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
            if kind is not None:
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


@vector_deletes_after_commit()
def replace_edited_turn(
    user_id: int,
    conversation_id: int,
    message_id: int,
    content: str,
    response: str,
    request_id: str = "",
) -> bool:
    """Save a finished edit: new text, new reply, later messages removed."""
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if request_id:
                kind = _request_kind(conn, user_id, conversation_id, request_id)
                if kind == "draft":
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
                """INSERT INTO messages
                   (conversation_id, user_id, role, content)
                   VALUES (?, ?, 'assistant', ?)""",
                (conversation_id, user_id, response),
            )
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
            _queue_conversation_embedding(conn, user_id, conversation_id)
            _delete_conversation_embedding_index(conn, conversation_id)
            return True
    finally:
        conn.close()


@vector_deletes_after_commit()
def replace_assistant_response(
    user_id: int,
    conversation_id: int,
    assistant_message_id: int,
    response: str,
    request_id: str = "",
) -> bool:
    """Replace one assistant response atomically and prevent duplicate retries."""
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")  # the duplicate check is part of the write
            if request_id:
                kind = _request_kind(conn, user_id, conversation_id, request_id)
                if kind == "draft":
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
            _queue_conversation_embedding(conn, user_id, conversation_id)
            _delete_conversation_embedding_index(conn, conversation_id)
            return True
    finally:
        conn.close()


@vector_deletes_after_commit()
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
            _delete_conversation_embedding_index(conn, conversation_id)
            deleted = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
            return deleted.rowcount == 1
    finally:
        conn.close()


def conversation_title_from_message(message: str) -> str:
    """Make a short sidebar title from the first user message."""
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
) -> None:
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
                existing = conn.execute(
                    """SELECT 1 FROM conversation_response_requests
                        WHERE conversation_id = ? AND user_id = ? AND request_id = ?""",
                    (conversation_id, user_id, request_id),
                ).fetchone()
                if existing is not None:
                    return
                conn.execute(
                    """INSERT INTO conversation_response_requests
                       (conversation_id, user_id, request_id)
                       VALUES (?, ?, ?)""",
                    (conversation_id, user_id, request_id),
                )

            # After an edit the (edited) user message is already stored and has
            # no answer yet. Saving it again would show the prompt twice, so in
            # that case only the assistant reply is appended.
            last = conn.execute(
                """SELECT role, content FROM messages
                    WHERE conversation_id = ? AND user_id = ?
                    ORDER BY message_id DESC LIMIT 1""",
                (conversation_id, user_id),
            ).fetchone()
            user_already_saved = (
                last is not None
                and last["role"] == "user"
                and last["content"] == user_content
            )
            new_rows = [(conversation_id, user_id, "assistant", assistant_content)]
            if not user_already_saved:
                new_rows.insert(0, (conversation_id, user_id, "user", user_content))
            conn.executemany(
                """INSERT INTO messages
                   (conversation_id, user_id, role, content)
                   VALUES (?, ?, ?, ?)""",
                new_rows,
            )
            title = conversation["title"]
            if title == "New chat":
                # Set the title once, from the first user message only.
                title = conversation_title_from_message(user_content)
            conn.execute(
                """UPDATE conversations
                      SET title = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE conversation_id = ? AND user_id = ?""",
                (title, conversation_id, user_id),
            )
            _queue_conversation_embedding(conn, user_id, conversation_id)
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
NOTE_WRITES = ("save_note", "update_note")
TASK_WRITES = ("create_task", "update_task")


def _purge_expired(conn) -> None:
    """Drop expired sessions and confirmations, and retry records too old to use."""
    now = int(time.time())
    conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
    conn.execute("DELETE FROM pending_confirmations WHERE expires_at <= ?", (now,))
    conn.execute(
        "DELETE FROM api_idempotency WHERE updated_at < ?",
        (now - IDEMPOTENCY_TTL_SECONDS,),
    )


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
        for field in ("title", "content"):
            if field in stored:
                stored[field] = ""
        conn.execute(
            """UPDATE api_idempotency SET response_json = ?
                WHERE user_id = ? AND idempotency_key = ?""",
            (json.dumps(stored, sort_keys=True), user_id, row["idempotency_key"]),
        )


@vector_deletes_after_commit()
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
    conn = get_connection()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO notes (user_id, title, content) VALUES (?, ?, ?)",
                (user_id, title, content),
            )
            note_id = cur.lastrowid
            _queue_note_embedding(conn, note_id, user_id, title, content)
            return note_id
    finally:
        conn.close()


def save_note_idempotent(
    user_id: int,
    title: str,
    content: str,
    idempotency_key: str,
) -> dict:
    # The payload hash is part of the key claim, preventing accidental reuse
    # for a different note while preserving the exact first response.
    return run_idempotent_request(
        user_id,
        idempotency_key,
        "save_note",
        {"title": title, "content": content},
        lambda conn: save_note_idempotent_in_transaction(
            conn, user_id, title, content
        ),
    )


def save_note_idempotent_in_transaction(conn, user_id, title, content) -> dict:
    if conn is None:
        note_id = save_note(user_id, title, content)
        return {
            "id": note_id,
            "title": title,
            "content": content,
            "created_at": "",
        }
    cur = conn.execute(
        "INSERT INTO notes (user_id, title, content) VALUES (?, ?, ?)",
        (user_id, title, content),
    )
    note_id = cur.lastrowid
    _queue_note_embedding(conn, note_id, user_id, title, content)
    return {
        "id": note_id,
        "title": title,
        "content": content,
        "created_at": "",
    }


@vector_deletes_after_commit()
def update_note(user_id: int, note_id: int, title: str, content: str) -> bool:
    """Update an owned note and queue its replacement vector."""
    conn = get_connection()
    try:
        with conn:
            # A content update invalidates the old point immediately and leaves
            # re-indexing to the existing retry queue.
            indexed = conn.execute(
                """SELECT i.collection
                     FROM note_embedding_index AS i
                     JOIN notes AS n ON n.id = i.note_id
                    WHERE i.note_id = ? AND n.user_id = ?""",
                (note_id, user_id),
            ).fetchone()
            note = conn.execute(
                "SELECT 1 FROM notes WHERE id = ? AND user_id = ?",
                (note_id, user_id),
            ).fetchone()
            if note is None:
                return False
            updated = conn.execute(
                "UPDATE notes SET title = ?, content = ? WHERE id = ? AND user_id = ?",
                (title, content, note_id, user_id),
            )
            if not updated.rowcount:
                return False
            conn.execute(
                "DELETE FROM note_embedding_index WHERE note_id = ?", (note_id,)
            )
            _queue_note_embedding(conn, note_id, user_id, title, content)
            if indexed is not None:
                delete_vectors_after_commit(indexed["collection"], [note_id])
            return True
    finally:
        conn.close()


def update_note_idempotent(
    user_id: int,
    note_id: int,
    title: str,
    content: str,
    idempotency_key: str,
) -> dict:
    def execute(conn) -> dict:
        if conn is None:
            if not update_note(user_id, note_id, title, content):
                return {"found": False}
            return {
                "found": True,
                "id": note_id,
                "title": title,
                "content": content,
                "created_at": "",
            }
        indexed = conn.execute(
            """SELECT i.collection
                 FROM note_embedding_index AS i
                 JOIN notes AS n ON n.id = i.note_id
                WHERE i.note_id = ? AND n.user_id = ?""",
            (note_id, user_id),
        ).fetchone()
        note = conn.execute(
            "SELECT 1 FROM notes WHERE id = ? AND user_id = ?",
            (note_id, user_id),
        ).fetchone()
        if note is None:
            return {"found": False}
        updated = conn.execute(
            "UPDATE notes SET title = ?, content = ? WHERE id = ? AND user_id = ?",
            (title, content, note_id, user_id),
        )
        if not updated.rowcount:
            return {"found": False}
        conn.execute(
            "DELETE FROM note_embedding_index WHERE note_id = ?", (note_id,)
        )
        _queue_note_embedding(conn, note_id, user_id, title, content)
        if indexed is not None:
            delete_vectors_after_commit(indexed["collection"], [note_id])
        return {
            "found": True,
            "id": note_id,
            "title": title,
            "content": content,
            "created_at": "",
        }

    return run_idempotent_request(
        user_id,
        idempotency_key,
        "update_note",
        {"note_id": note_id, "title": title, "content": content},
        execute,
    )


def search_notes(user_id: int, keyword: str) -> list[dict]:
    """Notes matching words of `keyword`, best first; all notes if it is blank."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT id, title, content, created_at
                 FROM notes
                WHERE user_id = ?
                ORDER BY id""",
            (user_id,),
        ).fetchall()
        if not keyword.strip():
            return [dict(row) for row in rows]
        return search_text.rank_by_keywords(rows, keyword)
    finally:
        conn.close()


def get_pending_note_embeddings(limit: int = 20, lease_owner: str | None = None) -> list[dict]:
    if not 1 <= limit <= 100:
        raise ValueError("Embedding batch size must be between 1 and 100.")
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            if lease_owner:
                conn.execute(
                    """UPDATE note_embedding_jobs
                          SET lease_owner = NULL, lease_until = 0
                        WHERE lease_until > 0 AND lease_until <= ?""",
                    (now,),
                )
            rows = conn.execute(
                """SELECT n.id, n.user_id, n.title, n.content
                     FROM note_embedding_jobs AS j
                     JOIN notes AS n ON n.id = j.note_id AND n.user_id = j.user_id
                    WHERE j.next_attempt_at <= ?
                      AND (
                           j.lease_owner IS NULL
                           OR j.lease_until <= ?
                           OR j.lease_owner = ?
                          )
                    ORDER BY j.next_attempt_at, j.note_id
                    LIMIT ?""",
                (now, now, lease_owner or "", limit),
            ).fetchall()
            if lease_owner:
                lease_until = now + 300
                conn.executemany(
                    """UPDATE note_embedding_jobs
                          SET lease_owner = ?, lease_until = ?
                        WHERE note_id = ?""",
                    [(lease_owner, lease_until, row["id"]) for row in rows],
                )
            return [dict(row) for row in rows]
    finally:
        conn.close()


def record_note_embedding_failure(note_id: int, error: str) -> None:
    conn = get_connection()
    try:
        with conn:
            row = conn.execute(
                "SELECT attempts FROM note_embedding_jobs WHERE note_id = ?",
                (note_id,),
            ).fetchone()
            if row is None:
                return
            attempts = row["attempts"] + 1
            retry_delay = min(3600, 2 ** min(attempts, 12))
            conn.execute(
                """UPDATE note_embedding_jobs
                      SET attempts = ?, next_attempt_at = ?, last_error = ?,
                          lease_owner = NULL, lease_until = 0
                    WHERE note_id = ?""",
                (
                    attempts,
                    int(time.time()) + retry_delay,
                    error[:500],
                    note_id,
                ),
            )
    finally:
        conn.close()


def get_pending_conversation_embeddings(
    limit: int = 20,
    lease_owner: str | None = None,
) -> list[dict]:
    if not 1 <= limit <= 100:
        raise ValueError("Embedding batch size must be between 1 and 100.")
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            if lease_owner:
                conn.execute(
                    """UPDATE conversation_embedding_jobs
                          SET lease_owner = NULL, lease_until = 0
                        WHERE lease_until > 0 AND lease_until <= ?""",
                    (now,),
                )
            rows = conn.execute(
                """SELECT c.conversation_id, c.user_id, c.title
                     FROM conversation_embedding_jobs AS j
                     JOIN conversations AS c
                       ON c.conversation_id = j.conversation_id
                      AND c.user_id = j.user_id
                    WHERE j.next_attempt_at <= ?
                      AND (
                           j.lease_owner IS NULL
                           OR j.lease_until <= ?
                           OR j.lease_owner = ?
                          )
                    ORDER BY j.next_attempt_at, j.conversation_id
                    LIMIT ?""",
                (now, now, lease_owner or "", limit),
            ).fetchall()
            if lease_owner:
                lease_until = now + 300
                conn.executemany(
                    """UPDATE conversation_embedding_jobs
                          SET lease_owner = ?, lease_until = ?
                        WHERE conversation_id = ?""",
                    [
                        (lease_owner, lease_until, row["conversation_id"])
                        for row in rows
                    ],
                )

            jobs = []
            for row in rows:
                messages = conn.execute(
                    """SELECT message_id AS id, role, content, created_at
                         FROM messages
                        WHERE conversation_id = ? AND user_id = ?
                        ORDER BY message_id""",
                    (row["conversation_id"], row["user_id"]),
                ).fetchall()
                message_rows = [dict(message) for message in messages]
                jobs.append(
                    {
                        **dict(row),
                        "id": row["conversation_id"],
                        "messages": message_rows,
                        "snapshot_hash": conversation_snapshot_hash(message_rows),
                    }
                )
            return jobs
    finally:
        conn.close()


def get_conversation_embedding_index(
    user_id: int,
    conversation_id: int,
) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT chunk_id, content_hash, model, dimensions, collection
                 FROM conversation_embedding_index
                WHERE user_id = ? AND conversation_id = ?""",
            (user_id, conversation_id),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def record_conversation_embedding_failure(
    conversation_id: int,
    error: str,
) -> None:
    conn = get_connection()
    try:
        with conn:
            row = conn.execute(
                """SELECT attempts FROM conversation_embedding_jobs
                     WHERE conversation_id = ?""",
                (conversation_id,),
            ).fetchone()
            if row is None:
                return
            attempts = row["attempts"] + 1
            retry_delay = min(3600, 2 ** min(attempts, 12))
            conn.execute(
                """UPDATE conversation_embedding_jobs
                      SET attempts = ?, next_attempt_at = ?, last_error = ?,
                          lease_owner = NULL, lease_until = 0
                    WHERE conversation_id = ?""",
                (attempts, int(time.time()) + retry_delay, error[:500], conversation_id),
            )
    finally:
        conn.close()


def upsert_conversation_embeddings(
    user_id: int,
    conversation_id: int,
    chunks: list[dict],
    embeddings: dict[str, list[float]],
    model: str,
    snapshot_hash: str,
) -> bool:
    """Commit a complete chunk snapshot only while the conversation is unchanged.

    Qdrant is written with no SQLite lock held; the snapshot is re-checked in
    the short transaction that records the index. Only the one embedding worker
    calls this, and any change to the chat queues a new job.
    """
    if not model:
        raise ValueError("Embedding model is required.")

    def load(conn) -> dict[str, dict] | None:
        """The current index rows, or None if the chat is gone or changed."""
        conversation = conn.execute(
            "SELECT 1 FROM conversations WHERE conversation_id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if conversation is None:
            return None
        current_rows = conn.execute(
            """SELECT message_id AS id, role, content
                 FROM messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY message_id""",
            (conversation_id, user_id),
        ).fetchall()
        if conversation_snapshot_hash([dict(row) for row in current_rows]) != snapshot_hash:
            return None
        existing_rows = conn.execute(
            """SELECT * FROM conversation_embedding_index
                 WHERE conversation_id = ? AND user_id = ?""",
            (conversation_id, user_id),
        ).fetchall()
        return {row["chunk_id"]: dict(row) for row in existing_rows}

    def reusable(previous: dict | None, chunk: dict) -> bool:
        return (
            previous is not None
            and previous["content_hash"] == chunk["content_hash"]
            and previous["model"] == model
        )

    conn = get_connection()
    try:
        existing = load(conn)
    finally:
        conn.close()
    if existing is None:
        return False

    # Write changed chunks to Qdrant with no lock held.
    stored = {}  # chunk_id -> (collection, dimensions) of a newly written vector
    for chunk in chunks:
        if reusable(existing.get(chunk["chunk_id"]), chunk):
            continue
        vector = embeddings.get(chunk["chunk_id"])
        if vector is None:
            raise ValueError("Missing embedding for a changed conversation chunk.")
        vector = validate_embedding_vector(vector)
        stored[chunk["chunk_id"]] = (
            note_vector_index.upsert(
                record_id=chunk["chunk_id"],
                user_id=user_id,
                vector=vector,
                model=model,
                content_hash=chunk["content_hash"],
                entity="conversations",
            ),
            len(vector),
        )
    return _record_conversation_embeddings(
        user_id, conversation_id, chunks, stored, model, load, reusable
    )


@vector_deletes_after_commit()
def _record_conversation_embeddings(
    user_id, conversation_id, chunks, stored, model, load, reusable
) -> bool:
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = load(conn)
            if existing is None:
                # Gone or changed while Qdrant was written. If gone, remove the
                # new points; if changed, its new job re-embeds the chat.
                exists = conn.execute(
                    "SELECT 1 FROM conversations WHERE conversation_id = ? AND user_id = ?",
                    (conversation_id, user_id),
                ).fetchone()
                if exists is None:
                    by_collection: dict[str, list[str]] = {}
                    for chunk_id, (collection, _) in stored.items():
                        by_collection.setdefault(collection, []).append(chunk_id)
                    for collection, chunk_ids in by_collection.items():
                        delete_vectors_after_commit(collection, chunk_ids)
                return False
            # A vector planned for reuse may have been deleted meanwhile (e.g. a
            # regeneration with the same text); its own job indexes it again.
            for chunk in chunks:
                if chunk["chunk_id"] not in stored and not reusable(
                    existing.get(chunk["chunk_id"]), chunk
                ):
                    return False
            current_ids = {chunk["chunk_id"] for chunk in chunks}

            # Remove stale SQL entries: chunk indexes can shift when a branch
            # is edited or a long turn is split differently.
            stale_rows = [row for key, row in existing.items() if key not in current_ids]
            if stale_rows:
                conn.executemany(
                    "DELETE FROM conversation_embedding_index WHERE chunk_id = ?",
                    [(row["chunk_id"],) for row in stale_rows],
                )

            replaced = []
            for chunk in chunks:
                previous = existing.get(chunk["chunk_id"])
                if chunk["chunk_id"] in stored:
                    collection, dimensions = stored[chunk["chunk_id"]]
                    if previous is not None and previous["collection"] != collection:
                        replaced.append((previous["collection"], chunk["chunk_id"]))
                else:
                    collection = previous["collection"]
                    dimensions = previous["dimensions"]

                conn.execute(
                    """INSERT INTO conversation_embedding_index
                           (chunk_id, conversation_id, user_id, message_start_id,
                            message_end_id, chunk_index, chunk_content, model,
                            dimensions, collection, content_hash, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(chunk_id) DO UPDATE SET
                           message_start_id = excluded.message_start_id,
                           message_end_id = excluded.message_end_id,
                           chunk_index = excluded.chunk_index,
                           chunk_content = excluded.chunk_content,
                           model = excluded.model,
                           dimensions = excluded.dimensions,
                           collection = excluded.collection,
                           content_hash = excluded.content_hash,
                           updated_at = excluded.updated_at""",
                    (
                        chunk["chunk_id"], conversation_id, user_id,
                        chunk["message_start_id"], chunk["message_end_id"],
                        chunk["chunk_index"], chunk["content"], model,
                        dimensions, collection, chunk["content_hash"], int(time.time()),
                    ),
                )

            stale_by_collection: dict[str, list[str]] = {}
            for row in stale_rows:
                stale_by_collection.setdefault(row["collection"], []).append(row["chunk_id"])
            for collection, chunk_ids in stale_by_collection.items():
                delete_vectors_after_commit(collection, chunk_ids)
            for collection, chunk_id in replaced:
                delete_vectors_after_commit(collection, [chunk_id])

            conn.execute(
                "DELETE FROM conversation_embedding_jobs WHERE conversation_id = ?",
                (conversation_id,),
            )
            return True
    finally:
        conn.close()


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


def search_conversations_keyword(
    user_id: int,
    keyword: str,
    limit: int = 20,
) -> list[dict]:
    """Fallback search over the authoritative SQL conversation history."""
    if not 1 <= limit <= 100:
        raise InvalidInput("Search limit must be between 1 and 100.")
    conn = get_connection()
    try:
        pattern = f"%{keyword.strip()}%"
        rows = conn.execute(
            """SELECT c.conversation_id, c.title, c.updated_at,
                      m.role, m.content, m.message_id
                 FROM conversations AS c
                 LEFT JOIN messages AS m
                   ON m.conversation_id = c.conversation_id AND m.user_id = c.user_id
                WHERE c.user_id = ?
                  AND (c.title LIKE ? OR m.content LIKE ?)
                ORDER BY c.updated_at DESC, m.message_id DESC""",
            (user_id, pattern, pattern),
        ).fetchall()
        results = []
        seen = set()
        for row in rows:
            conversation_id = row["conversation_id"]
            if conversation_id in seen:
                continue
            seen.add(conversation_id)
            excerpt = f"[{row['role'].upper()}] {row['content']}" if row["content"] else row["title"]
            results.append(
                {
                    "conversation_id": conversation_id,
                    "title": row["title"],
                    "excerpt": excerpt[:700],
                    "updated_at": row["updated_at"],
                    "score": 0.0,
                    "message_start_id": row["message_id"] or 0,
                    "message_end_id": row["message_id"] or 0,
                }
            )
            if len(results) >= limit:
                break
        return results
    finally:
        conn.close()


def search_conversations_hybrid(
    user_id: int,
    keyword: str,
    query_embedding: list[float],
    model: str,
    limit: int = 20,
) -> list[dict]:
    """Rank indexed conversation chunks by semantic similarity plus keywords."""
    query_vector = validate_embedding_vector(query_embedding)
    if not model:
        raise ValueError("Embedding model is required.")
    if not 1 <= limit <= 100:
        raise InvalidInput("Search limit must be between 1 and 100.")

    conn = get_connection()
    try:
        vector_matches = dict(
            note_vector_index.search(
                user_id=user_id,
                vector=query_vector,
                model=model,
                limit=max(limit * 4, 20),
                entity="conversations",
            )
        )
        matching_chunks = set(vector_matches)
        pattern = f"%{keyword.strip()}%"
        rows = conn.execute(
            """SELECT i.chunk_id, i.conversation_id, i.message_start_id,
                      i.message_end_id, i.chunk_content, i.content_hash,
                      i.model, i.dimensions, c.title, c.updated_at
                 FROM conversation_embedding_index AS i
                 JOIN conversations AS c
                   ON c.conversation_id = i.conversation_id AND c.user_id = i.user_id
                WHERE i.user_id = ?
                  AND (i.chunk_id IN ({placeholders})
                       OR i.chunk_content LIKE ? OR c.title LIKE ?)""".format(
                           placeholders=(
                               ",".join("?" for _ in matching_chunks)
                               if matching_chunks else "NULL"
                           )
                       ),
            [user_id, *matching_chunks, pattern, pattern],
        ).fetchall()

        best_by_conversation = {}
        for row in rows:
            similarity = vector_matches.get(row["chunk_id"])
            is_keyword_match = bool(keyword.strip()) and (
                keyword.casefold() in row["chunk_content"].casefold()
                or keyword.casefold() in row["title"].casefold()
            )
            if (
                row["model"] != model
                or row["dimensions"] != len(query_vector)
                or hashlib.sha256(row["chunk_content"].encode("utf-8")).hexdigest()
                != row["content_hash"]
            ):
                similarity = None
            if similarity is None and not is_keyword_match:
                continue
            semantic_score = (similarity + 1) / 2 if similarity is not None else 0
            score = 0.8 * semantic_score + 0.2 * is_keyword_match
            result = {
                "conversation_id": row["conversation_id"],
                "title": row["title"],
                "excerpt": row["chunk_content"][:700],
                "updated_at": row["updated_at"],
                "score": score,
                "message_start_id": row["message_start_id"],
                "message_end_id": row["message_end_id"],
            }
            previous = best_by_conversation.get(row["conversation_id"])
            if previous is None or result["score"] > previous["score"]:
                best_by_conversation[row["conversation_id"]] = result

        # Keep recently written, not-yet-embedded chats searchable while the
        # background worker catches up (and during temporary Qdrant outages).
        for fallback in search_conversations_keyword(
            user_id, keyword, limit=max(limit * 2, 20)
        ):
            fallback_id = fallback["conversation_id"]
            if fallback_id not in best_by_conversation:
                fallback["score"] = 0.2
                best_by_conversation[fallback_id] = fallback

        ranked = sorted(
            best_by_conversation.values(),
            key=lambda item: item["updated_at"] or "",
            reverse=True,
        )
        # Vector search has no relevance cutoff, so unrelated chats get high
        # similarity. A title containing the query is the strongest signal:
        # rank those first, then by score, keeping recency as a tie-breaker.
        needle = keyword.strip().casefold()
        ranked.sort(
            key=lambda item: (
                bool(needle) and needle in (item["title"] or "").casefold(),
                item["score"],
            ),
            reverse=True,
        )
        return ranked[:limit]
    finally:
        conn.close()


def get_legacy_note_embedding(note_id: int) -> dict | None:
    # Read a legacy vector only for migration. It avoids re-calling Gemini
    # when the stored model and content hash still match the current note.
    conn = get_connection()
    try:
        if not _table_exists(conn, "note_embeddings_legacy"):
            return None
        row = conn.execute(
            """SELECT model, dimensions, embedding, content_hash
                 FROM note_embeddings_legacy WHERE note_id = ?""",
            (note_id,),
        ).fetchone()
        if row is None:
            return None
        dimensions = row["dimensions"]
        if dimensions <= 0 or len(row["embedding"]) != dimensions * 4:
            raise ValueError(f"Legacy embedding for note {note_id} is malformed.")
        return {
            "model": row["model"],
            "embedding": list(struct.unpack(f"<{dimensions}f", row["embedding"])),
            "content_hash": row["content_hash"],
        }
    finally:
        conn.close()


def _float_vector(values: list[float]) -> list[float]:
    return validate_embedding_vector(values)


def upsert_note_embedding(
    user_id: int,
    note_id: int,
    embedding: list[float],
    model: str,
    content_hash: str,
) -> bool:
    """Idempotently replace the searchable vector for an owned note.

    Qdrant is written with no SQLite lock held, then the index row is recorded
    only if the note still has the embedded text. Only the one embedding worker
    calls this, so a newer text's vector cannot be overwritten meanwhile: a
    change deletes the index row and queues a job that embeds the new text.
    """
    vector = _float_vector(embedding)
    if not model or not content_hash:
        raise ValueError("Embedding model and content hash are required.")

    def current_hash(conn) -> str | None:
        note = conn.execute(
            "SELECT title, content FROM notes WHERE id = ? AND user_id = ?",
            (note_id, user_id),
        ).fetchone()
        return None if note is None else note_content_hash(note["title"], note["content"])

    conn = get_connection()
    try:
        if current_hash(conn) != content_hash:  # missing, not owned, or stale
            return False
    finally:
        conn.close()

    collection = note_vector_index.upsert(
        record_id=note_id,
        user_id=user_id,
        vector=vector,
        model=model,
        content_hash=content_hash,
    )
    return _record_note_embedding(
        user_id, note_id, len(vector), model, content_hash, collection, current_hash
    )


@vector_deletes_after_commit()
def _record_note_embedding(
    user_id, note_id, dimensions, model, content_hash, collection, current_hash
) -> bool:
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            current = current_hash(conn)
            if current is None:
                # Deleted while Qdrant was written: remove the new point too.
                delete_vectors_after_commit(collection, [note_id])
                return False
            if current != content_hash:
                return False  # changed meanwhile; its own job re-embeds it

            previous = conn.execute(
                "SELECT collection FROM note_embedding_index WHERE note_id = ?",
                (note_id,),
            ).fetchone()
            if previous is not None and previous["collection"] != collection:
                delete_vectors_after_commit(previous["collection"], [note_id])
            conn.execute(
                """INSERT INTO note_embedding_index
                       (note_id, user_id, model, dimensions, collection,
                        content_hash, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(note_id) DO UPDATE SET
                       user_id = excluded.user_id,
                       model = excluded.model,
                       dimensions = excluded.dimensions,
                       collection = excluded.collection,
                       content_hash = excluded.content_hash,
                       updated_at = excluded.updated_at""",
                (
                    note_id,
                    user_id,
                    model,
                    dimensions,
                    collection,
                    content_hash,
                    int(time.time()),
                ),
            )
            if _table_exists(conn, "note_embeddings_legacy"):
                conn.execute(
                    "DELETE FROM note_embeddings_legacy WHERE note_id = ?",
                    (note_id,),
                )
            conn.execute(
                "DELETE FROM note_embedding_jobs WHERE note_id = ?",
                (note_id,),
            )
            return True
    finally:
        conn.close()


def search_notes_hybrid(
    user_id: int,
    keyword: str,
    query_embedding: list[float],
    model: str,
    limit: int = 20,
) -> list[dict]:
    """Combine Qdrant similarity with word matching."""
    query_vector = _float_vector(query_embedding)
    if not model:
        raise ValueError("Embedding model is required.")
    if not 1 <= limit <= 100:
        raise InvalidInput("Search limit must be between 1 and 100.")

    conn = get_connection()
    try:
        # Qdrant provides semantic candidates; SQLite adds exact keyword
        # matches and then validates ownership, model, dimensions, and hash.
        vector_matches = dict(
            note_vector_index.search(
                user_id=user_id,
                vector=query_vector,
                model=model,
                limit=limit,
            )
        )
        keyword_scores = search_text.keyword_scores(
            conn.execute(
                "SELECT id, title, content FROM notes WHERE user_id = ?",
                (user_id,),
            ).fetchall(),
            keyword,
        )
        candidate_ids = set(vector_matches) | set(keyword_scores)
        if not candidate_ids:
            return []
        placeholders = ",".join("?" for _ in candidate_ids)
        rows = conn.execute(
            f"""SELECT id, title, content, created_at
                  FROM notes
                 WHERE user_id = ? AND id IN ({placeholders})""",
            [user_id, *candidate_ids],
        ).fetchall()
        indexed_rows = conn.execute(
            f"""SELECT note_id, model, dimensions, content_hash
                  FROM note_embedding_index
                 WHERE user_id = ? AND note_id IN ({placeholders})""",
            [user_id, *candidate_ids],
        ).fetchall()
        indexed_by_id = {row["note_id"]: row for row in indexed_rows}
        ranked = []
        for row in rows:
            index_entry = indexed_by_id.get(row["id"])
            similarity = vector_matches.get(row["id"])
            if (
                index_entry is None
                or index_entry["model"] != model
                or index_entry["dimensions"] != len(query_vector)
                or index_entry["content_hash"]
                != note_content_hash(row["title"], row["content"])
            ):
                similarity = None
            word_score = keyword_scores.get(row["id"], 0)
            if not search_text.is_relevant(similarity, word_score):
                continue
            semantic_score = (similarity + 1) / 2 if similarity is not None else 0
            score = 0.7 * semantic_score + 0.3 * word_score
            ranked.append((score, row))

        ranked.sort(key=lambda result: (-result[0], result[1]["id"]))
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "content": row["content"],
                "created_at": row["created_at"],
            }
            for _, row in ranked[:limit]
        ]
    finally:
        conn.close()


@vector_deletes_after_commit()
def clear_notes(user_id: int) -> int:
    """Delete all notes owned by a user and return the number deleted."""
    conn = get_connection()
    try:
        with conn:
            # Read the user's own points before deleting the SQL note rows.
            indexed_rows = conn.execute(
                """SELECT note_id, collection FROM note_embedding_index
                     WHERE user_id = ?""",
                (user_id,),
            ).fetchall()
            by_collection: dict[str, list[int]] = {}
            for row in indexed_rows:
                by_collection.setdefault(row["collection"], []).append(row["note_id"])
            cur = conn.execute("DELETE FROM notes WHERE user_id = ?", (user_id,))
            _forget_stored_text(conn, user_id, NOTE_WRITES)
            for collection, note_ids in by_collection.items():
                delete_vectors_after_commit(collection, note_ids)
            return cur.rowcount
    finally:
        conn.close()


@vector_deletes_after_commit()
def delete_note(user_id: int, note_id: int) -> bool:
    """Delete one owned note and its searchable vector."""
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            note = conn.execute(
                "SELECT id FROM notes WHERE id = ? AND user_id = ?",
                (note_id, user_id),
            ).fetchone()
            if note is None:
                return False

            indexed = conn.execute(
                """SELECT collection FROM note_embedding_index
                     WHERE note_id = ? AND user_id = ?""",
                (note_id, user_id),
            ).fetchone()
            if _table_exists(conn, "note_embeddings_legacy"):
                conn.execute(
                    "DELETE FROM note_embeddings_legacy WHERE note_id = ?",
                    (note_id,),
                )
            deleted = conn.execute(
                "DELETE FROM notes WHERE id = ? AND user_id = ?",
                (note_id, user_id),
            )
            _forget_stored_text(conn, user_id, NOTE_WRITES, note_id)
            if indexed is not None:
                delete_vectors_after_commit(indexed["collection"], [note_id])
            return deleted.rowcount > 0
    finally:
        conn.close()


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
) -> None:
    """Remember the one token that may confirm `action` in this conversation."""
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """INSERT INTO pending_confirmations
                       (user_id, conversation_id, action, token_hash, expires_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(user_id, conversation_id, action) DO UPDATE SET
                       token_hash = excluded.token_hash,
                       expires_at = excluded.expires_at""",
                (
                    user_id,
                    conversation_id,
                    action,
                    _hash_token(token),
                    int(time.time()) + ttl_seconds,
                ),
            )
    finally:
        conn.close()


def _consume_confirmation(
    conn, user_id: int, action: str, confirmation: tuple[int, str]
) -> None:
    """Use up a confirmation inside the transaction that does the delete."""
    conversation_id, token = confirmation
    used = conn.execute(
        """DELETE FROM pending_confirmations
            WHERE user_id = ? AND conversation_id = ? AND action = ?
              AND token_hash = ? AND expires_at > ?""",
        (user_id, conversation_id, action, _hash_token(token), int(time.time())),
    )
    if used.rowcount != 1:
        raise ConfirmationInvalid("This confirmation is no longer valid.")


def clear_notes_in_transaction(conn, user_id: int) -> dict:
    if conn is None:
        return {"deleted_count": clear_notes(user_id)}
    indexed_rows = conn.execute(
        """SELECT note_id, collection FROM note_embedding_index
             WHERE user_id = ?""",
        (user_id,),
    ).fetchall()
    by_collection: dict[str, list[int]] = {}
    for row in indexed_rows:
        by_collection.setdefault(row["collection"], []).append(row["note_id"])
    cur = conn.execute("DELETE FROM notes WHERE user_id = ?", (user_id,))
    _forget_stored_text(conn, user_id, NOTE_WRITES)
    for collection, note_ids in by_collection.items():
        delete_vectors_after_commit(collection, note_ids)
    return {"deleted_count": cur.rowcount}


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


def _parse_due_at(due_at_local: str, timezone_name: str) -> int:
    if not isinstance(due_at_local, str) or not due_at_local.strip():
        raise InvalidInput(
            "Deadline must be an ISO 8601 date or datetime."
        )

    value = due_at_local.strip()
    zone = _timezone_info(timezone_name)

    try:
        relative = re.fullmatch(
            r"(today|tomorrow)(?:\s+at\s+(\d{1,2}(?::\d{2})?\s*[AaPp][Mm]|\d{1,2}:\d{2}))?",
            value,
            re.IGNORECASE,
        )

        if relative:
            target_date = datetime.now(zone).date()

            if relative.group(1).lower() == "tomorrow":
                target_date += timedelta(days=1)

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
        raise InvalidInput(
            "Deadline must use ISO 8601, such as 2026-12-01 or "
            "2026-12-01T09:00."
        ) from exc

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


def create_task_idempotent(
    user_id: int,
    title: str,
    due_at_local: str,
    idempotency_key: str,
) -> dict:
    return run_idempotent_request(
        user_id,
        idempotency_key,
        "create_task",
        {"title": title, "due_at_local": due_at_local},
        lambda conn: create_task_in_transaction(
            conn, user_id, title, due_at_local
        ),
    )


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


def update_task_deadline_in_transaction(
    conn, user_id: int, task_id: int, due_at_local: str
) -> dict:
    if conn is None:
        return update_task_deadline(user_id, task_id, due_at_local)
    task = conn.execute(
        "SELECT completed FROM tasks WHERE id = ? AND user_id = ?",
        (task_id, user_id),
    ).fetchone()
    if task is None:
        return {"found": False}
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
    return {"found": True, **_task_from_row(row)}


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
            return cur.rowcount > 0
    finally:
        conn.close()


def delete_task_idempotent(
    user_id: int,
    task_id: int,
    idempotency_key: str,
) -> dict:
    def execute(conn) -> dict:
        if conn is None:
            return {"success": delete_task(user_id, task_id)}
        conn.execute(
            "DELETE FROM task_reminders WHERE task_id = ? AND user_id = ?",
            (task_id, user_id),
        )
        deleted = conn.execute(
            "DELETE FROM tasks WHERE id = ? AND user_id = ?",
            (task_id, user_id),
        ).rowcount
        _forget_stored_text(conn, user_id, TASK_WRITES, task_id)
        return {"success": deleted > 0}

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
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days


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


def get_session_user(token: str) -> int | None:
    """Return the user_id for a valid, unexpired token, else None."""
    if not token:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT user_id FROM sessions WHERE token_hash = ? AND expires_at > ?",
            (_hash_token(token), int(time.time())),
        ).fetchone()
    finally:
        conn.close()
    return row["user_id"] if row else None


def get_session_username(token: str) -> str | None:
    """Return the username for a valid session without exposing session tokens."""
    if not token:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT u.username
                 FROM sessions AS s
                 JOIN users AS u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?""",
            (_hash_token(token), int(time.time())),
        ).fetchone()
    finally:
        conn.close()
    return row["username"] if row else None


def delete_session(token: str) -> None:
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),)
            )
    finally:
        conn.close()