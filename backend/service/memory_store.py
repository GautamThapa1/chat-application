"""Persistence for user memories: thin wrappers over text_items."""

from backend.service import db, text_items
from backend.service.text_items import MEMORY


def _queue_memory_embedding(conn, memory_id, user_id, title, content, *, reset_attempts=True):
    text_items.queue_embedding(
        conn, MEMORY, memory_id, user_id, title, content, reset_attempts=reset_attempts
    )


def _migrate_legacy_memory_notes(conn) -> None:
    rows = conn.execute(
        """SELECT id, user_id, title, content, created_at
             FROM notes
            WHERE lower(trim(title)) LIKE 'memory:%'"""
    ).fetchall()
    for row in rows:
        title = row["title"].strip()[7:].strip() or "Memory"
        cursor = conn.execute(
            """INSERT INTO memories (user_id, title, content, created_at)
               VALUES (?, ?, ?, ?)""",
            (row["user_id"], title, row["content"], row["created_at"]),
        )
        _queue_memory_embedding(
            conn,
            cursor.lastrowid,
            row["user_id"],
            title,
            row["content"],
        )
        indexed = conn.execute(
            """SELECT collection FROM note_embedding_index
                 WHERE note_id = ? AND user_id = ?""",
            (row["id"], row["user_id"]),
        ).fetchone()
        if indexed is not None:
            db.delete_vectors_after_commit(indexed["collection"], [row["id"]])
        if db._table_exists(conn, "note_embeddings_legacy"):
            conn.execute(
                "DELETE FROM note_embeddings_legacy WHERE note_id = ?",
                (row["id"],),
            )
        conn.execute("DELETE FROM notes WHERE id = ?", (row["id"],))


def _reconcile_memory_embedding_jobs(conn) -> None:
    text_items.reconcile_jobs(conn, MEMORY)


def init_memory_storage(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            title      TEXT NOT NULL,
            content    TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memory_embedding_index (
            memory_id     INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
            user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            model         TEXT NOT NULL,
            dimensions    INTEGER NOT NULL CHECK (dimensions > 0),
            collection    TEXT NOT NULL,
            content_hash  TEXT NOT NULL,
            updated_at    INTEGER NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memory_embedding_jobs (
            memory_id       INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
            user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            attempts        INTEGER NOT NULL DEFAULT 0,
            next_attempt_at INTEGER NOT NULL DEFAULT 0,
            last_error      TEXT,
            lease_owner     TEXT,
            lease_until     INTEGER NOT NULL DEFAULT 0
        )
    """)
    job_columns = {
        row["name"] for row in conn.execute(
            'PRAGMA table_info("memory_embedding_jobs")'
        )
    }
    if "lease_owner" not in job_columns:
        conn.execute(
            "ALTER TABLE memory_embedding_jobs ADD COLUMN lease_owner TEXT"
        )
    if "lease_until" not in job_columns:
        conn.execute(
            "ALTER TABLE memory_embedding_jobs "
            "ADD COLUMN lease_until INTEGER NOT NULL DEFAULT 0"
        )
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memory_embedding_dedupe (
            memory_id     INTEGER NOT NULL,
            content_hash  TEXT NOT NULL,
            model         TEXT NOT NULL,
            PRIMARY KEY (memory_id, content_hash, model),
            FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
        )
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_user "
        "ON memories(user_id, id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_embedding_index_user "
        "ON memory_embedding_index(user_id, memory_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_embedding_jobs_due "
        "ON memory_embedding_jobs(next_attempt_at, memory_id)"
    )
    _migrate_legacy_memory_notes(conn)
    _reconcile_memory_embedding_jobs(conn)


def save_memory_idempotent_in_transaction(conn, user_id: int, title: str, content: str) -> dict:
    return text_items.save_in_transaction(conn, MEMORY, user_id, title, content)


def save_memory(user_id: int, title: str, content: str) -> int:
    return text_items.save(MEMORY, user_id, title, content)


def save_memory_idempotent(user_id: int, title: str, content: str, idempotency_key: str) -> dict:
    return text_items.save_idempotent(MEMORY, user_id, title, content, idempotency_key)


def list_memories(user_id: int, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
    return text_items.list_items(MEMORY, user_id, limit, offset)


def search_memories(user_id: int, keyword: str) -> list[dict]:
    return text_items.search(MEMORY, user_id, keyword)




def update_memory(user_id: int, memory_id: int, title: str, content: str) -> bool:
    return text_items.update(MEMORY, user_id, memory_id, title, content)


def update_memory_idempotent(
    user_id: int, memory_id: int, title: str, content: str, idempotency_key: str
) -> dict:
    return text_items.update_idempotent(
        MEMORY, user_id, memory_id, title, content, idempotency_key
    )




def delete_memory(user_id: int, memory_id: int) -> bool:
    return text_items.delete(MEMORY, user_id, memory_id)


def delete_memory_idempotent(user_id: int, memory_id: int, idempotency_key: str) -> dict:
    return text_items.delete_idempotent(MEMORY, user_id, memory_id, idempotency_key)


def get_pending_memory_embeddings(limit: int = 20, lease_owner: str | None = None) -> list[dict]:
    return text_items.get_pending(MEMORY, limit, lease_owner)


def record_memory_embedding_failure(memory_id: int, error: str) -> None:
    text_items.record_failure(MEMORY, memory_id, error)


def upsert_memory_embedding(
    user_id: int, memory_id: int, embedding: list[float], model: str, content_hash: str
) -> bool:
    return text_items.upsert_embedding(
        MEMORY, user_id, memory_id, embedding, model, content_hash
    )




def search_memories_hybrid(
    user_id: int, keyword: str, query_embedding: list[float], model: str, limit: int = 20
) -> list[dict]:
    return text_items.search_hybrid(
        MEMORY, user_id, keyword, query_embedding, model, limit
    )
