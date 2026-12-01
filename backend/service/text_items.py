"""Persistence and embedding lifecycle shared by notes and memories.

Each kind is described by an `ItemKind`. Table and column names come only
from the constants below, never from user input, so building them into SQL
text is safe.
"""

import time
from dataclasses import dataclass

from backend.embeddings import (
    embedding_model,
    note_content_hash,
    validate_embedding_vector,
)
from backend.service import db, note_vector_index, search_text


@dataclass(frozen=True)
class ItemKind:
    name: str
    table: str
    id_column: str
    index_table: str
    jobs_table: str
    dedupe_table: str
    vector_entity: str
    write_ops: tuple[str, ...]
    # Notes list everything for a blank search; memories reject it.
    blank_search_lists_all: bool
    # Notes still carry vectors from the old SQLite table during migration.
    legacy_table: str | None = None


NOTE = ItemKind(
    name="note",
    table="notes",
    id_column="note_id",
    index_table="note_embedding_index",
    jobs_table="note_embedding_jobs",
    dedupe_table="note_embedding_dedupe",
    vector_entity="notes",
    write_ops=("save_note", "update_note"),
    blank_search_lists_all=True,
    legacy_table="note_embeddings_legacy",
)

MEMORY = ItemKind(
    name="memory",
    table="memories",
    id_column="memory_id",
    index_table="memory_embedding_index",
    jobs_table="memory_embedding_jobs",
    dedupe_table="memory_embedding_dedupe",
    vector_entity="memories",
    write_ops=("save_memory", "update_memory"),
    blank_search_lists_all=False,
)


def _has_legacy(conn, kind: ItemKind) -> bool:
    return kind.legacy_table is not None and db._table_exists(conn, kind.legacy_table)


def _result(item_id: int, title: str, content: str) -> dict:
    return {"id": item_id, "title": title, "content": content, "created_at": ""}


# --------------------------------------------------------------------------- #
# Embedding queue
# --------------------------------------------------------------------------- #
def queue_embedding(
    conn,
    kind: ItemKind,
    item_id: int,
    user_id: int,
    title: str,
    content: str,
    *,
    reset_attempts: bool = True,
) -> None:
    model = embedding_model()
    content_hash = note_content_hash(title, content)
    # A persistent dedupe key makes worker restarts and duplicate queue calls
    # converge on the same item/model/content combination.
    conn.execute(
        f"""INSERT OR IGNORE INTO {kind.dedupe_table}
               ({kind.id_column}, content_hash, model)
           VALUES (?, ?, ?)""",
        (item_id, content_hash, model),
    )
    if reset_attempts:
        conn.execute(
            f"""INSERT INTO {kind.jobs_table} ({kind.id_column}, user_id)
               VALUES (?, ?)
               ON CONFLICT({kind.id_column}) DO UPDATE SET
                   user_id = excluded.user_id,
                   attempts = 0,
                   next_attempt_at = 0,
                   last_error = NULL""",
            (item_id, user_id),
        )
    else:
        conn.execute(
            f"""INSERT OR IGNORE INTO {kind.jobs_table} ({kind.id_column}, user_id)
               VALUES (?, ?)""",
            (item_id, user_id),
        )


def reconcile_jobs(conn, kind: ItemKind) -> None:
    """Queue items whose model or content changed since they were indexed."""
    rows = conn.execute(
        f"""SELECT t.id, t.user_id, t.title, t.content, e.model, e.content_hash
             FROM {kind.table} AS t
             LEFT JOIN {kind.index_table} AS e ON e.{kind.id_column} = t.id"""
    ).fetchall()
    current_model = embedding_model()
    for row in rows:
        if (
            row["model"] == current_model
            and row["content_hash"] == note_content_hash(row["title"], row["content"])
        ):
            continue
        queue_embedding(
            conn, kind, row["id"], row["user_id"], row["title"], row["content"],
            reset_attempts=False,
        )
    if _has_legacy(conn, kind):
        legacy_rows = conn.execute(
            f"""SELECT e.{kind.id_column} AS id, e.user_id, t.title, t.content
                 FROM {kind.legacy_table} AS e
                 JOIN {kind.table} AS t
                   ON t.id = e.{kind.id_column} AND t.user_id = e.user_id"""
        ).fetchall()
        for row in legacy_rows:
            queue_embedding(
                conn, kind, row["id"], row["user_id"], row["title"], row["content"],
                reset_attempts=False,
            )


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #
def save_in_transaction(conn, kind: ItemKind, user_id: int, title: str, content: str) -> dict:
    if conn is None:
        return _result(save(kind, user_id, title, content), title, content)
    cur = conn.execute(
        f"INSERT INTO {kind.table} (user_id, title, content) VALUES (?, ?, ?)",
        (user_id, title, content),
    )
    item_id = cur.lastrowid
    queue_embedding(conn, kind, item_id, user_id, title, content)
    return _result(item_id, title, content)


def save(kind: ItemKind, user_id: int, title: str, content: str) -> int:
    conn = db.get_connection()
    try:
        with conn:
            return save_in_transaction(conn, kind, user_id, title, content)["id"]
    finally:
        conn.close()


def save_idempotent(
    kind: ItemKind, user_id: int, title: str, content: str, idempotency_key: str
) -> dict:
    # The payload hash is part of the key claim, preventing accidental reuse
    # for a different item while preserving the exact first response.
    return db.run_idempotent_request(
        user_id,
        idempotency_key,
        kind.write_ops[0],
        {"title": title, "content": content},
        lambda conn: save_in_transaction(conn, kind, user_id, title, content),
    )


def update_in_transaction(
    conn, kind: ItemKind, user_id: int, item_id: int, title: str, content: str
) -> dict:
    indexed = conn.execute(
        f"""SELECT collection FROM {kind.index_table}
             WHERE {kind.id_column} = ? AND user_id = ?""",
        (item_id, user_id),
    ).fetchone()
    updated = conn.execute(
        f"UPDATE {kind.table} SET title = ?, content = ? WHERE id = ? AND user_id = ?",
        (title, content, item_id, user_id),
    )
    if not updated.rowcount:
        return {"found": False}
    # A content update invalidates the old point immediately and leaves
    # re-indexing to the retry queue.
    conn.execute(
        f"DELETE FROM {kind.index_table} WHERE {kind.id_column} = ?", (item_id,)
    )
    queue_embedding(conn, kind, item_id, user_id, title, content)
    if indexed is not None:
        db.delete_vectors_after_commit(indexed["collection"], [item_id])
    return {"found": True, **_result(item_id, title, content)}


@db.vector_deletes_after_commit()
def update(kind: ItemKind, user_id: int, item_id: int, title: str, content: str) -> bool:
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return update_in_transaction(
                conn, kind, user_id, item_id, title, content
            )["found"]
    finally:
        conn.close()


def update_idempotent(
    kind: ItemKind,
    user_id: int,
    item_id: int,
    title: str,
    content: str,
    idempotency_key: str,
) -> dict:
    def execute(conn) -> dict:
        if conn is None:
            if not update(kind, user_id, item_id, title, content):
                return {"found": False}
            return {"found": True, **_result(item_id, title, content)}
        return update_in_transaction(conn, kind, user_id, item_id, title, content)

    return db.run_idempotent_request(
        user_id,
        idempotency_key,
        kind.write_ops[1],
        {kind.id_column: item_id, "title": title, "content": content},
        execute,
    )


def delete_in_transaction(conn, kind: ItemKind, user_id: int, item_id: int) -> dict:
    indexed = conn.execute(
        f"""SELECT collection FROM {kind.index_table}
             WHERE {kind.id_column} = ? AND user_id = ?""",
        (item_id, user_id),
    ).fetchone()
    deleted = conn.execute(
        f"DELETE FROM {kind.table} WHERE id = ? AND user_id = ?",
        (item_id, user_id),
    )
    if not deleted.rowcount:
        return {"success": False}
    if _has_legacy(conn, kind):
        conn.execute(
            f"DELETE FROM {kind.legacy_table} WHERE {kind.id_column} = ?", (item_id,)
        )
    db._forget_stored_text(conn, user_id, kind.write_ops, item_id)
    if indexed is not None:
        db.delete_vectors_after_commit(indexed["collection"], [item_id])
    return {"success": True}


@db.vector_deletes_after_commit()
def delete(kind: ItemKind, user_id: int, item_id: int) -> bool:
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return delete_in_transaction(conn, kind, user_id, item_id)["success"]
    finally:
        conn.close()


def delete_idempotent(
    kind: ItemKind, user_id: int, item_id: int, idempotency_key: str
) -> dict:
    def execute(conn) -> dict:
        if conn is None:
            return {"success": delete(kind, user_id, item_id)}
        return delete_in_transaction(conn, kind, user_id, item_id)

    return db.run_idempotent_request(
        user_id,
        idempotency_key,
        f"delete_{kind.name}",
        {kind.id_column: item_id},
        execute,
    )


# --------------------------------------------------------------------------- #
# Reads
# --------------------------------------------------------------------------- #
def list_items(
    kind: ItemKind, user_id: int, limit: int = 20, offset: int = 0
) -> tuple[list[dict], int]:
    if not 1 <= limit <= 100:
        raise db.InvalidInput("Limit must be between 1 and 100.")
    if offset < 0:
        raise db.InvalidInput("Offset cannot be negative.")
    conn = db.get_connection()
    try:
        rows = conn.execute(
            f"""SELECT id, title, content, created_at FROM {kind.table}
                WHERE user_id = ? ORDER BY id DESC LIMIT ? OFFSET ?""",
            (user_id, limit, offset),
        ).fetchall()
        total = conn.execute(
            f"SELECT COUNT(*) FROM {kind.table} WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
        return [dict(row) for row in rows], total
    finally:
        conn.close()


def search(kind: ItemKind, user_id: int, keyword: str) -> list[dict]:
    """Items matching words of `keyword`, best first."""
    if not keyword.strip() and not kind.blank_search_lists_all:
        raise db.InvalidInput("Keyword cannot be blank.")
    conn = db.get_connection()
    try:
        rows = conn.execute(
            f"""SELECT id, title, content, created_at FROM {kind.table}
                WHERE user_id = ? ORDER BY id""",
            (user_id,),
        ).fetchall()
        if not keyword.strip():
            return [dict(row) for row in rows]
        return search_text.rank_by_keywords(rows, keyword.strip())
    finally:
        conn.close()


def search_hybrid(
    kind: ItemKind,
    user_id: int,
    keyword: str,
    query_embedding: list[float],
    model: str,
    limit: int = 20,
) -> list[dict]:
    """Combine Qdrant similarity with word matching."""
    query_vector = validate_embedding_vector(query_embedding)
    if not model:
        raise ValueError("Embedding model is required.")
    if not 1 <= limit <= 100:
        raise db.InvalidInput("Search limit must be between 1 and 100.")

    conn = db.get_connection()
    try:
        # Qdrant provides semantic candidates; SQLite adds exact keyword
        # matches and then validates ownership, model, dimensions, and hash.
        vector_matches = dict(
            note_vector_index.search(
                user_id=user_id,
                vector=query_vector,
                model=model,
                limit=limit,
                entity=kind.vector_entity,
            )
        )
        keyword_scores = search_text.keyword_scores(
            conn.execute(
                f"SELECT id, title, content FROM {kind.table} WHERE user_id = ?",
                (user_id,),
            ).fetchall(),
            keyword,
        )
        candidate_ids = set(vector_matches) | set(keyword_scores)
        if not candidate_ids:
            return []
        placeholders = ",".join("?" for _ in candidate_ids)
        rows = conn.execute(
            f"""SELECT id, title, content, created_at FROM {kind.table}
                 WHERE user_id = ? AND id IN ({placeholders})""",
            [user_id, *candidate_ids],
        ).fetchall()
        indexed_rows = conn.execute(
            f"""SELECT {kind.id_column} AS id, model, dimensions, content_hash
                  FROM {kind.index_table}
                 WHERE user_id = ? AND {kind.id_column} IN ({placeholders})""",
            [user_id, *candidate_ids],
        ).fetchall()
        indexed_by_id = {row["id"]: row for row in indexed_rows}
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
            ranked.append((0.7 * semantic_score + 0.3 * word_score, row))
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


# --------------------------------------------------------------------------- #
# Embedding worker
# --------------------------------------------------------------------------- #
def get_pending(
    kind: ItemKind, limit: int = 20, lease_owner: str | None = None
) -> list[dict]:
    if not 1 <= limit <= 100:
        raise ValueError("Embedding batch size must be between 1 and 100.")
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            if lease_owner:
                conn.execute(
                    f"""UPDATE {kind.jobs_table}
                          SET lease_owner = NULL, lease_until = 0
                        WHERE lease_until > 0 AND lease_until <= ?""",
                    (now,),
                )
            rows = conn.execute(
                f"""SELECT t.id, t.user_id, t.title, t.content
                     FROM {kind.jobs_table} AS j
                     JOIN {kind.table} AS t
                       ON t.id = j.{kind.id_column} AND t.user_id = j.user_id
                    WHERE j.next_attempt_at <= ?
                      AND (j.lease_owner IS NULL OR j.lease_until <= ?
                           OR j.lease_owner = ?)
                    ORDER BY j.next_attempt_at, j.{kind.id_column}
                    LIMIT ?""",
                (now, now, lease_owner or "", limit),
            ).fetchall()
            if lease_owner:
                conn.executemany(
                    f"""UPDATE {kind.jobs_table}
                          SET lease_owner = ?, lease_until = ?
                        WHERE {kind.id_column} = ?""",
                    [(lease_owner, now + 300, row["id"]) for row in rows],
                )
            return [dict(row) for row in rows]
    finally:
        conn.close()


def record_failure(kind: ItemKind, item_id: int, error: str) -> None:
    conn = db.get_connection()
    try:
        with conn:
            row = conn.execute(
                f"SELECT attempts FROM {kind.jobs_table} WHERE {kind.id_column} = ?",
                (item_id,),
            ).fetchone()
            if row is None:
                return
            attempts = row["attempts"] + 1
            retry_delay = min(3600, 2 ** min(attempts, 12))
            conn.execute(
                f"""UPDATE {kind.jobs_table}
                      SET attempts = ?, next_attempt_at = ?, last_error = ?,
                          lease_owner = NULL, lease_until = 0
                    WHERE {kind.id_column} = ?""",
                (attempts, int(time.time()) + retry_delay, error[:500], item_id),
            )
    finally:
        conn.close()


def upsert_embedding(
    kind: ItemKind,
    user_id: int,
    item_id: int,
    embedding: list[float],
    model: str,
    content_hash: str,
) -> bool:
    """Idempotently replace the searchable vector for an owned item.

    Qdrant is written with no SQLite lock held, then the index row is recorded
    only if the item still has the embedded text. Only the one embedding worker
    calls this, so a newer text's vector cannot be overwritten meanwhile: a
    change deletes the index row and queues a job that embeds the new text.
    """
    vector = validate_embedding_vector(embedding)
    if not model or not content_hash:
        raise ValueError("Embedding model and content hash are required.")

    def current_hash(conn) -> str | None:
        row = conn.execute(
            f"SELECT title, content FROM {kind.table} WHERE id = ? AND user_id = ?",
            (item_id, user_id),
        ).fetchone()
        return None if row is None else note_content_hash(row["title"], row["content"])

    conn = db.get_connection()
    try:
        if current_hash(conn) != content_hash:  # missing, not owned, or stale
            return False
    finally:
        conn.close()

    collection = note_vector_index.upsert(
        record_id=item_id,
        user_id=user_id,
        vector=vector,
        model=model,
        content_hash=content_hash,
        entity=kind.vector_entity,
    )
    return _record_embedding(
        kind, user_id, item_id, len(vector), model, content_hash, collection, current_hash
    )


@db.vector_deletes_after_commit()
def _record_embedding(
    kind, user_id, item_id, dimensions, model, content_hash, collection, current_hash
) -> bool:
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            current = current_hash(conn)
            if current is None:
                # Deleted while Qdrant was written: remove the new point too.
                db.delete_vectors_after_commit(collection, [item_id])
                return False
            if current != content_hash:
                return False  # changed meanwhile; its own job re-embeds it

            previous = conn.execute(
                f"SELECT collection FROM {kind.index_table} WHERE {kind.id_column} = ?",
                (item_id,),
            ).fetchone()
            if previous is not None and previous["collection"] != collection:
                db.delete_vectors_after_commit(previous["collection"], [item_id])
            conn.execute(
                f"""INSERT INTO {kind.index_table}
                       ({kind.id_column}, user_id, model, dimensions, collection,
                        content_hash, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT({kind.id_column}) DO UPDATE SET
                       user_id = excluded.user_id,
                       model = excluded.model,
                       dimensions = excluded.dimensions,
                       collection = excluded.collection,
                       content_hash = excluded.content_hash,
                       updated_at = excluded.updated_at""",
                (item_id, user_id, model, dimensions, collection, content_hash,
                 int(time.time())),
            )
            if _has_legacy(conn, kind):
                conn.execute(
                    f"DELETE FROM {kind.legacy_table} WHERE {kind.id_column} = ?",
                    (item_id,),
                )
            conn.execute(
                f"DELETE FROM {kind.jobs_table} WHERE {kind.id_column} = ?", (item_id,)
            )
            return True
    finally:
        conn.close()
