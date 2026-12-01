"""Persistence and embedding lifecycle shared by notes and memories.

Both live in the `items` table, told apart by `kind`. Every query on
`items` filters by `user_id` and `kind`, and raw SQL against these tables
lives only in this module.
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
    name: str  # the `kind` column value
    id_field: str  # id name in retry payloads, kept so stored hashes still match
    vector_entity: str
    write_ops: tuple[str, ...]
    # Notes list everything for a blank search; memories reject it.
    blank_search_lists_all: bool


NOTE = ItemKind(
    name="note",
    id_field="note_id",
    vector_entity="notes",
    write_ops=("save_note", "update_note"),
    blank_search_lists_all=True,
)

MEMORY = ItemKind(
    name="memory",
    id_field="memory_id",
    vector_entity="memories",
    write_ops=("save_memory", "update_memory"),
    blank_search_lists_all=False,
)

KINDS = {kind.name: kind for kind in (NOTE, MEMORY)}


def _result(item_id: int, title: str, content: str) -> dict:
    return {"id": item_id, "title": title, "content": content, "created_at": ""}


# --------------------------------------------------------------------------- #
# Embedding queue
# --------------------------------------------------------------------------- #
def queue_embedding(
    conn,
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
        """INSERT OR IGNORE INTO item_embedding_dedupe (item_id, content_hash, model)
           VALUES (?, ?, ?)""",
        (item_id, content_hash, model),
    )
    if reset_attempts:
        conn.execute(
            """INSERT INTO item_embedding_jobs (item_id, user_id)
               VALUES (?, ?)
               ON CONFLICT(item_id) DO UPDATE SET
                   user_id = excluded.user_id,
                   attempts = 0,
                   next_attempt_at = 0,
                   last_error = NULL""",
            (item_id, user_id),
        )
    else:
        conn.execute(
            "INSERT OR IGNORE INTO item_embedding_jobs (item_id, user_id) VALUES (?, ?)",
            (item_id, user_id),
        )


def reconcile_jobs(conn) -> None:
    """Queue items whose model or content changed since they were indexed."""
    rows = conn.execute(
        """SELECT t.id, t.user_id, t.title, t.content, e.model, e.content_hash
             FROM items AS t
             LEFT JOIN item_embedding_index AS e ON e.item_id = t.id"""
    ).fetchall()
    current_model = embedding_model()
    for row in rows:
        if (
            row["model"] == current_model
            and row["content_hash"] == note_content_hash(row["title"], row["content"])
        ):
            continue
        queue_embedding(
            conn, row["id"], row["user_id"], row["title"], row["content"],
            reset_attempts=False,
        )


def convert_legacy_memory_titles(conn) -> None:
    """Turn notes titled "Memory: ..." (the old way to save one) into memories."""
    rows = conn.execute(
        """SELECT id, user_id, title, content FROM items
            WHERE kind = 'note' AND lower(trim(title)) LIKE 'memory:%'"""
    ).fetchall()
    for row in rows:
        title = row["title"].strip()[7:].strip() or "Memory"
        conn.execute(
            "UPDATE items SET kind = 'memory', title = ? WHERE id = ? AND kind = 'note'",
            (title, row["id"]),
        )
        indexed = conn.execute(
            "SELECT collection FROM item_embedding_index WHERE item_id = ?",
            (row["id"],),
        ).fetchone()
        if indexed is not None:
            conn.execute("DELETE FROM item_embedding_index WHERE item_id = ?", (row["id"],))
            db.delete_vectors_after_commit(indexed["collection"], [row["id"]])
        queue_embedding(conn, row["id"], row["user_id"], title, row["content"])


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #
def save_in_transaction(conn, kind: ItemKind, user_id: int, title: str, content: str) -> dict:
    if conn is None:
        return _result(save(kind, user_id, title, content), title, content)
    cur = conn.execute(
        "INSERT INTO items (user_id, kind, title, content) VALUES (?, ?, ?, ?)",
        (user_id, kind.name, title, content),
    )
    item_id = cur.lastrowid
    queue_embedding(conn, item_id, user_id, title, content)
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


def _indexed_collection(conn, kind: ItemKind, user_id: int, item_id: int):
    return conn.execute(
        """SELECT i.collection
             FROM item_embedding_index AS i
             JOIN items AS t ON t.id = i.item_id
            WHERE i.item_id = ? AND t.user_id = ? AND t.kind = ?""",
        (item_id, user_id, kind.name),
    ).fetchone()


def update_in_transaction(
    conn, kind: ItemKind, user_id: int, item_id: int, title: str, content: str
) -> dict:
    indexed = _indexed_collection(conn, kind, user_id, item_id)
    updated = conn.execute(
        """UPDATE items SET title = ?, content = ?
            WHERE id = ? AND user_id = ? AND kind = ?""",
        (title, content, item_id, user_id, kind.name),
    )
    if not updated.rowcount:
        return {"found": False}
    # A content update invalidates the old point immediately and leaves
    # re-indexing to the retry queue.
    conn.execute("DELETE FROM item_embedding_index WHERE item_id = ?", (item_id,))
    queue_embedding(conn, item_id, user_id, title, content)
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
        {kind.id_field: item_id, "title": title, "content": content},
        execute,
    )


def delete_in_transaction(conn, kind: ItemKind, user_id: int, item_id: int) -> dict:
    indexed = _indexed_collection(conn, kind, user_id, item_id)
    deleted = conn.execute(
        "DELETE FROM items WHERE id = ? AND user_id = ? AND kind = ?",
        (item_id, user_id, kind.name),
    )
    if not deleted.rowcount:
        return {"success": False}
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
        {kind.id_field: item_id},
        execute,
    )


def clear_in_transaction(conn, kind: ItemKind, user_id: int) -> int:
    """Delete every item of this kind for the user; return how many."""
    indexed_rows = conn.execute(
        """SELECT i.item_id, i.collection
             FROM item_embedding_index AS i
             JOIN items AS t ON t.id = i.item_id
            WHERE t.user_id = ? AND t.kind = ?""",
        (user_id, kind.name),
    ).fetchall()
    by_collection: dict[str, list[int]] = {}
    for row in indexed_rows:
        by_collection.setdefault(row["collection"], []).append(row["item_id"])
    cur = conn.execute(
        "DELETE FROM items WHERE user_id = ? AND kind = ?", (user_id, kind.name)
    )
    db._forget_stored_text(conn, user_id, kind.write_ops)
    for collection, item_ids in by_collection.items():
        db.delete_vectors_after_commit(collection, item_ids)
    return cur.rowcount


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
            """SELECT id, title, content, created_at FROM items
                WHERE user_id = ? AND kind = ?
                ORDER BY id DESC LIMIT ? OFFSET ?""",
            (user_id, kind.name, limit, offset),
        ).fetchall()
        total = conn.execute(
            "SELECT COUNT(*) FROM items WHERE user_id = ? AND kind = ?",
            (user_id, kind.name),
        ).fetchone()[0]
        return [dict(row) for row in rows], total
    finally:
        conn.close()


def _rows_for_search(conn, kind: ItemKind, user_id: int):
    return conn.execute(
        """SELECT id, title, content, created_at FROM items
            WHERE user_id = ? AND kind = ? ORDER BY id""",
        (user_id, kind.name),
    ).fetchall()


def search(kind: ItemKind, user_id: int, keyword: str) -> list[dict]:
    """Items matching words of `keyword`, best first."""
    keyword = keyword.strip()
    if not keyword and not kind.blank_search_lists_all:
        raise db.InvalidInput("Keyword cannot be blank.")
    conn = db.get_connection()
    try:
        rows = _rows_for_search(conn, kind, user_id)
        if not keyword:
            return [dict(row) for row in rows]
        return search_text.rank_by_keywords(rows, keyword)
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
        # matches and then validates ownership, kind, model, dimensions, hash.
        vector_matches = dict(
            note_vector_index.search(
                user_id=user_id,
                vector=query_vector,
                model=model,
                limit=limit,
                entity=kind.vector_entity,
            )
        )
        rows_by_id = {row["id"]: row for row in _rows_for_search(conn, kind, user_id)}
        keyword_scores = search_text.keyword_scores(list(rows_by_id.values()), keyword)
        candidate_ids = (set(vector_matches) | set(keyword_scores)) & set(rows_by_id)
        if not candidate_ids:
            return []
        placeholders = ",".join("?" for _ in candidate_ids)
        indexed_rows = conn.execute(
            f"""SELECT item_id, model, dimensions, content_hash
                  FROM item_embedding_index
                 WHERE user_id = ? AND item_id IN ({placeholders})""",
            [user_id, *candidate_ids],
        ).fetchall()
        indexed_by_id = {row["item_id"]: row for row in indexed_rows}
        ranked = []
        for item_id in candidate_ids:
            row = rows_by_id[item_id]
            index_entry = indexed_by_id.get(item_id)
            similarity = vector_matches.get(item_id)
            if (
                index_entry is None
                or index_entry["model"] != model
                or index_entry["dimensions"] != len(query_vector)
                or index_entry["content_hash"]
                != note_content_hash(row["title"], row["content"])
            ):
                similarity = None
            word_score = keyword_scores.get(item_id, 0)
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
    limit: int = 20, lease_owner: str | None = None, kind: ItemKind | None = None
) -> list[dict]:
    """Claim due embedding jobs; each row carries its `kind`.

    One queue serves every kind. `kind` narrows it, for callers that only
    handle one kind.
    """
    if not 1 <= limit <= 100:
        raise ValueError("Embedding batch size must be between 1 and 100.")
    kind_names = [kind.name] if kind else list(KINDS)
    kind_marks = ",".join("?" for _ in kind_names)
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            if lease_owner:
                conn.execute(
                    """UPDATE item_embedding_jobs
                          SET lease_owner = NULL, lease_until = 0
                        WHERE lease_until > 0 AND lease_until <= ?""",
                    (now,),
                )
            rows = conn.execute(
                f"""SELECT t.id, t.user_id, t.kind, t.title, t.content
                     FROM item_embedding_jobs AS j
                     JOIN items AS t ON t.id = j.item_id AND t.user_id = j.user_id
                    WHERE t.kind IN ({kind_marks})
                      AND j.next_attempt_at <= ?
                      AND (j.lease_owner IS NULL OR j.lease_until <= ?
                           OR j.lease_owner = ?)
                    ORDER BY j.next_attempt_at, j.item_id
                    LIMIT ?""",
                (*kind_names, now, now, lease_owner or "", limit),
            ).fetchall()
            if lease_owner:
                conn.executemany(
                    """UPDATE item_embedding_jobs
                          SET lease_owner = ?, lease_until = ?
                        WHERE item_id = ?""",
                    [(lease_owner, now + 300, row["id"]) for row in rows],
                )
            return [dict(row) for row in rows]
    finally:
        conn.close()


def record_failure(item_id: int, error: str) -> None:
    conn = db.get_connection()
    try:
        with conn:
            row = conn.execute(
                "SELECT attempts FROM item_embedding_jobs WHERE item_id = ?",
                (item_id,),
            ).fetchone()
            if row is None:
                return
            attempts = row["attempts"] + 1
            retry_delay = min(3600, 2 ** min(attempts, 12))
            conn.execute(
                """UPDATE item_embedding_jobs
                      SET attempts = ?, next_attempt_at = ?, last_error = ?,
                          lease_owner = NULL, lease_until = 0
                    WHERE item_id = ?""",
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
            "SELECT title, content FROM items WHERE id = ? AND user_id = ? AND kind = ?",
            (item_id, user_id, kind.name),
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
        item_id, user_id, len(vector), model, content_hash, collection, current_hash
    )


@db.vector_deletes_after_commit()
def _record_embedding(
    item_id, user_id, dimensions, model, content_hash, collection, current_hash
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
                "SELECT collection FROM item_embedding_index WHERE item_id = ?",
                (item_id,),
            ).fetchone()
            if previous is not None and previous["collection"] != collection:
                db.delete_vectors_after_commit(previous["collection"], [item_id])
            conn.execute(
                """INSERT INTO item_embedding_index
                       (item_id, user_id, model, dimensions, collection,
                        content_hash, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(item_id) DO UPDATE SET
                       user_id = excluded.user_id,
                       model = excluded.model,
                       dimensions = excluded.dimensions,
                       collection = excluded.collection,
                       content_hash = excluded.content_hash,
                       updated_at = excluded.updated_at""",
                (item_id, user_id, model, dimensions, collection, content_hash,
                 int(time.time())),
            )
            conn.execute("DELETE FROM item_embedding_jobs WHERE item_id = ?", (item_id,))
            return True
    finally:
        conn.close()
