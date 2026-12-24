"""SQLite persistence for accounts and user-owned application data."""

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


from backend import sqlcipher
from backend.llm import ports

logger = logging.getLogger(__name__)


# DB_PATH lets Docker keep the database on a mounted volume (e.g. /data/app.db).
DB_PATH = os.getenv("DB_PATH", "app.db")
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _database_key() -> str:
    return sqlcipher.database_key(ENV_PATH)


_apply_database_key = sqlcipher.apply_key  # db_backup opens its copies with it


def get_connection():
    return sqlcipher.connect(DB_PATH, ENV_PATH)


def purge_expired() -> None:
    """The periodic purge (hourly, and at startup through init_db)."""
    conn = get_connection()
    try:
        with conn:
            _purge_expired(conn)
    finally:
        conn.close()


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
                    title_pending   INTEGER NOT NULL DEFAULT 0,
                    UNIQUE (conversation_id, user_id)
                )
            """)
            # 1 while the title is only the one made from a message (see
            # name_conversation). Chats from before the column keep theirs.
            if "title_pending" not in _table_columns(conn, "conversations"):
                conn.execute("ALTER TABLE conversations ADD COLUMN "
                             "title_pending INTEGER NOT NULL DEFAULT 0")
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
            # LangGraph checkpoints: the agent's state for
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
            from backend.chat import attachments, journal, trackers

            attachments.create_tables(conn)
            journal.create_tables(conn)
            trackers.create_tables(conn)
            # The turn running on a chat (plan 3: turns run in the web app, which
            # may die mid-turn). Cards a turn parks stay hidden until its reply
            # is saved, and a turn that never ends has its thread dropped.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS turn_markers (
                    conversation_id INTEGER PRIMARY KEY,
                    user_id    INTEGER NOT NULL,
                    request_id TEXT NOT NULL,
                    started_at INTEGER NOT NULL,
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE
                )
            """)
            # One row per web search attempt, for the daily and monthly caps.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS web_searches (
                    search_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at INTEGER NOT NULL,
                    credits    INTEGER NOT NULL DEFAULT 1,
                    extra      INTEGER NOT NULL DEFAULT 0
                )
            """)
            for column, default in (("credits", 1), ("extra", 0)):
                if column not in _table_columns(conn, "web_searches"):  # a table from before them
                    conn.execute(f"ALTER TABLE web_searches ADD COLUMN {column} "
                                 f"INTEGER NOT NULL DEFAULT {default}")
            from backend.chat import usage_store  # it imports this module
            usage_store.create_tables(conn)
            _purge_expired(conn)
    finally:
        conn.close()


MAX_MESSAGE_CHARS = 10_000
MAX_REQUEST_ID_CHARS = 64


class StaleVersion(Exception):
    """The item changed since the user read it; the message is for the user."""


# The LLM library's error classes, so the library and chat catch the same ones.
InvalidInput = ports.InvalidInput  # bad input, with a message written for the user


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


def title_pending(user_id: int, conversation_id: int) -> bool:
    """Whether the chat's title is still the one made from a message."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT title_pending FROM conversations WHERE conversation_id = ? AND user_id = ?",
            (conversation_id, user_id)).fetchone()
        return bool(row and row["title_pending"])
    finally:
        conn.close()


def name_conversation(user_id: int, conversation_id: int, title: str) -> bool:
    """Replace a title made from a message, once. The chat keeps its place in
    the list (updated_at), since nothing was said in it."""
    conn = get_connection()
    try:
        with conn:
            return conn.execute(
                """UPDATE conversations SET title = ?, title_pending = 0
                    WHERE conversation_id = ? AND user_id = ? AND title_pending = 1""",
                (title.strip()[:120], conversation_id, user_id)).rowcount == 1
    finally:
        conn.close()


def get_conversation_messages(user_id: int, conversation_id: int) -> list[dict]:
    """Saved messages, each with the metadata of its images ("attachments")."""
    from backend.chat import attachments  # it imports this module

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


def set_turn_marker(user_id: int, conversation_id: int, request_id: str,
                    now: int | None = None) -> dict | None:
    """Mark a turn as running on a chat; returns the marker it replaced."""
    now = int(time.time()) if now is None else now
    conn = get_connection()
    try:
        with conn:
            previous = conn.execute(
                "SELECT request_id, started_at FROM turn_markers"
                " WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id)).fetchone()
            conn.execute(
                """INSERT INTO turn_markers (conversation_id, user_id, request_id, started_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(conversation_id) DO UPDATE SET
                       request_id = excluded.request_id, started_at = excluded.started_at
                    WHERE user_id = excluded.user_id""",
                (conversation_id, user_id, request_id, now))
            return dict(previous) if previous else None
    finally:
        conn.close()


def turn_marker(user_id: int, conversation_id: int) -> dict | None:
    """The running turn's marker, with `saved` true if its request saved a reply."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT request_id, started_at FROM turn_markers"
            " WHERE conversation_id = ? AND user_id = ?",
            (conversation_id, user_id)).fetchone()
        if row is None:
            return None
        kind = _request_kind(conn, user_id, conversation_id, row["request_id"])
        return {**dict(row), "kind": kind}
    finally:
        conn.close()


def turn_marker_kind(user_id: int, conversation_id: int, request_id: str) -> str | None:
    conn = get_connection()
    try:
        return _request_kind(conn, user_id, conversation_id, request_id)
    finally:
        conn.close()


def clear_turn_marker(user_id: int, conversation_id: int, request_id: str) -> None:
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "DELETE FROM turn_markers WHERE conversation_id = ? AND user_id = ?"
                " AND request_id = ?", (conversation_id, user_id, request_id))
    finally:
        conn.close()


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
) -> bool:
    """Save a finished edit: new text, new reply, later messages removed.
    (Its Undo cards live in records, plan 2b.)"""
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
            ).lastrowid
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
) -> bool:
    """Replace one assistant response atomically and prevent duplicate retries.
    The message keeps its id (its Undo cards, in records, stay with it)."""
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

    if len(title) > _TITLE_CHARS:
        title = _shortened_title(title)
    return title[0].upper() + title[1:]


_TITLE_CHARS = 48
# Where a phrase ends: a comma, semicolon or a joining word before the next one.
_PHRASE_END = re.compile(r"\s*[,;]\s+|\s+(?:and|but|then|so|because)\s+", re.IGNORECASE)
# Small words a cut title should not end on ("... and add a").
_DANGLING = {"a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "at", "by",
             "for", "with", "from", "we", "i", "my", "your", "is", "was", "were", "it"}


def _shortened_title(title: str) -> str:
    """A long title cut where a phrase ends, or else at a word with "…",
    so sidebar labels never stop mid-phrase."""
    head = title[:_TITLE_CHARS + 1]
    ends = [m.start() for m in _PHRASE_END.finditer(head) if m.start() >= 16]
    if ends:
        return title[:ends[-1]].rstrip(" ,.:;!?")
    words = title[:_TITLE_CHARS].split()
    if len(title) > _TITLE_CHARS and not title[_TITLE_CHARS].isspace() and len(words) > 1:
        words.pop()  # a cut-off word
    while len(words) > 1 and words[-1].casefold() in _DANGLING:
        words.pop()
    return " ".join(words).rstrip(" ,.:;!?") + "…"


def save_conversation(
    user_id: int,
    conversation_id: int,
    user_content: str,
    assistant_content: str,
    request_id: str = "",
    attachment_ids=(),
    keep_clear_cards: list[str] | None = None,
    stop_save: bool = False,
    require_claim: bool = False,
) -> str:
    """Save one question and reply, once per request_id.

    `stop_save` is the Stop's save of the partial text. It takes over a Stop's
    claim ('stopping'); the service's own save of the full reply raises
    ReplyStopped when it finds one. Both the service and the orchestrator
    make a stop save: whichever commits first wins, and the other gets
    "saved" (kind 'stopped'), even with other text. `require_claim` (the
    service's) writes nothing without a claim and returns "not_claimed".

    `attachment_ids` (pending uploads) are linked to the user message in the
    same transaction; an unusable one raises InvalidInput and saves nothing.
    Given `keep_clear_cards` (the delete cards this reply asked for), every
    other pending delete card of the conversation is dropped with the save: a
    new message moves on from the cards of earlier turns. A stopped reply's
    save passes none and keeps them.
    Returns "saved", or "already_completed" if this request already saved a
    reply other than `assistant_content`.
    """
    from backend.chat import attachments  # it imports this module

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
            conn.execute(
                insert, (conversation_id, user_id, "assistant", assistant_content)
            ).lastrowid
            if stop_save and request_id:
                conn.execute(
                    """UPDATE conversation_response_requests SET user_message_id = ?
                        WHERE conversation_id = ? AND user_id = ? AND request_id = ?""",
                    (user_message_id, conversation_id, user_id, request_id),
                )
            attachments.link_to_message(conn, user_id, user_message_id, attachment_ids)
            if keep_clear_cards is not None:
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
            title, made = conversation["title"], False
            if title == "New chat":
                made = True
                # Set the title once, from the first user message only.
                title = conversation_title_from_message(
                    user_content, has_images=bool(attachment_ids)
                )
            conn.execute(
                """UPDATE conversations
                      SET title = ?, updated_at = CURRENT_TIMESTAMP,
                          title_pending = MAX(title_pending, ?)
                    WHERE conversation_id = ? AND user_id = ?""",
                (title, int(made), conversation_id, user_id),
            )
            return "saved"
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Notes
# --------------------------------------------------------------------------- #
IdempotencyConflict = ports.IdempotencyConflict  # a retry key reused for another request


class IdempotencyInProgress(TimeoutError):
    """Raised when a concurrent request owns the processing lease."""


def _payload_hash(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


IDEMPOTENCY_TTL_SECONDS = 7 * 24 * 3600


def _purge_expired(conn) -> None:
    """Drop expired confirmations, retry records too old to use and stale files.

    Sessions live in the auth service, which purges its own."""
    now = int(time.time())
    conn.execute("DELETE FROM pending_confirmations WHERE expires_at <= ?", (now,))
    conn.execute(
        "DELETE FROM api_idempotency WHERE updated_at < ?",
        (now - IDEMPOTENCY_TTL_SECONDS,),
    )
    # attachments imports db, so import it here rather than at module top.
    from backend.chat import attachments

    attachments.purge_attachments(conn, now)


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


def confirmation_key(conn, user_id: int, action: str, confirmation: tuple) -> str:
    """A stable name for the pending card a confirmation picks (its token hash),
    so a delete another service runs for it can be retried once; raises
    ConfirmationInvalid if there is no such card."""
    conversation_id, token, *rest = confirmation
    where = "user_id = ? AND conversation_id = ? AND action = ? AND expires_at > ?"
    params = [user_id, conversation_id, action, int(time.time())]
    if token is not None:
        where += " AND token_hash = ?"
        params.append(_hash_token(token))
    if rest:
        where += " AND scope = ?"
        params.append(rest[0])
    row = conn.execute(f"SELECT token_hash FROM pending_confirmations WHERE {where}",
                       params).fetchone()
    if row is None:
        raise ConfirmationInvalid("This confirmation is no longer valid.")
    return row["token_hash"]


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
            return True
    finally:
        conn.close()


MAX_TASK_TITLE = 200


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
    credits: int = 1,
    extra: bool = False,
) -> bool:
    """Count one web question if every cap allows it (UTC day and month): the
    user's questions this day and month, and the search credits everyone used
    this month. `extra` is a second round of a question already counted: it uses
    credits, not another of the user's questions."""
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
                "SELECT COUNT(*) FROM web_searches"
                " WHERE user_id = ? AND created_at >= ? AND NOT extra",
                (user_id, day_start),
            ).fetchone()[0]
            this_month = conn.execute(
                "SELECT COALESCE(SUM(credits), 0) FROM web_searches WHERE created_at >= ?",
                (month_start,),
            ).fetchone()[0]
            own_month = conn.execute(
                "SELECT COUNT(*) FROM web_searches"
                " WHERE user_id = ? AND created_at >= ? AND NOT extra",
                (user_id, month_start),
            ).fetchone()[0]
            over = not extra and (today >= daily_limit or own_month >= user_monthly_limit)
            if over or this_month + credits > monthly_limit:
                return False
            conn.execute(
                "INSERT INTO web_searches (user_id, created_at, credits, extra)"
                " VALUES (?, ?, ?, ?)",
                (user_id, now, credits, int(extra)),
            )
            return True
    finally:
        conn.close()


def _hash_token(token: str) -> str:
    """Store only a hash of a confirmation token, never the token itself."""
    return hashlib.sha256(token.encode()).hexdigest()
