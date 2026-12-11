"""Persistence and embedding lifecycle shared by notes and memories.

Both live in the `items` table, told apart by `kind`. Every query on
`items` filters by `user_id` and `kind`, and raw SQL against these tables
lives only in this module.
"""

import time
from dataclasses import dataclass

from backend.llm.embeddings import (
    embedding_model,
    note_content_hash,
    validate_embedding_vector,
)
from backend.chat import db, search_text, vectors


@dataclass(frozen=True)
class ItemKind:
    name: str  # the `kind` column value
    id_field: str  # id name in retry payloads, kept so stored hashes still match
    write_ops: tuple[str, ...]
    # Notes list everything for a blank search; memories reject it.
    blank_search_lists_all: bool


NOTE = ItemKind(
    name="note",
    id_field="note_id",
    write_ops=("save_note", "update_note"),
    blank_search_lists_all=True,
)

MEMORY = ItemKind(
    name="memory",
    id_field="memory_id",
    write_ops=("save_memory", "update_memory"),
    blank_search_lists_all=False,
)

# Journal entries; their date, category and tags live in journal.py's tables.
JOURNAL = ItemKind(
    name="journal",
    id_field="entry_id",
    write_ops=("save_journal", "update_journal"),
    blank_search_lists_all=False,
)

KINDS = {kind.name: kind for kind in (NOTE, MEMORY, JOURNAL)}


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
        """SELECT t.id, t.user_id, t.title, t.content, v.model, v.content_hash
             FROM items AS t
             LEFT JOIN item_vectors AS v ON v.item_id = t.id"""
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


def save_request(kind: ItemKind, user_id: int, title: str, content: str) -> tuple:
    """(operation, payload, execute) of a save, for an idempotent runner."""
    return (
        kind.write_ops[0],
        {"title": title, "content": content},
        lambda conn: save_in_transaction(conn, kind, user_id, title, content),
    )


def save_idempotent(
    kind: ItemKind, user_id: int, title: str, content: str, idempotency_key: str
) -> dict:
    # The payload hash is part of the key claim, preventing accidental reuse
    # for a different item while preserving the exact first response.
    operation, payload, execute = save_request(kind, user_id, title, content)
    return db.run_idempotent_request(
        user_id, idempotency_key, operation, payload, execute)


def update_in_transaction(
    conn, kind: ItemKind, user_id: int, item_id: int, title: str, content: str,
    expected: dict | None = None,
) -> dict:
    """Replace an item's text. `before` holds the text it replaced, for an undo.

    `expected` (an Undo's) refuses the write unless the item still holds it
    (`db.check_expected`)."""
    old = conn.execute(
        "SELECT title, content FROM items WHERE id = ? AND user_id = ? AND kind = ?",
        (item_id, user_id, kind.name),
    ).fetchone()
    if old is None:
        return {"found": False}
    db.check_expected(
        "save_note", expected, {"title": old["title"], "content": old["content"]})
    conn.execute(
        """UPDATE items SET title = ?, content = ?
            WHERE id = ? AND user_id = ? AND kind = ?""",
        (title, content, item_id, user_id, kind.name),
    )
    # An earlier reply's Undo card would write back text this replaced.
    db.drop_reply_changes(conn, user_id, kind.name, item_id)
    # The old vector describes the old text; the queue makes the new one.
    conn.execute("DELETE FROM item_vectors WHERE item_id = ?", (item_id,))
    queue_embedding(conn, item_id, user_id, title, content)
    return {
        "found": True,
        **_result(item_id, title, content),
        "before": {"title": old["title"], "content": old["content"]},
    }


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
    expected: dict | None = None,
) -> dict:
    def execute(conn) -> dict:
        if conn is None:
            conn = db.get_connection()
            try:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    return update_in_transaction(
                        conn, kind, user_id, item_id, title, content, expected)
            finally:
                conn.close()
        return update_in_transaction(conn, kind, user_id, item_id, title, content, expected)

    payload = {kind.id_field: item_id, "title": title, "content": content}
    if expected is not None:
        payload["expected"] = expected
    return db.run_idempotent_request(
        user_id, idempotency_key, kind.write_ops[1], payload, execute)


def title_of(kind: ItemKind, user_id: int, item_id: int) -> str | None:
    """The title of one of the user's items, or None if there is no such item."""
    conn = db.get_connection()
    try:
        row = conn.execute(
            "SELECT title FROM items WHERE id = ? AND user_id = ? AND kind = ?",
            (item_id, user_id, kind.name),
        ).fetchone()
    finally:
        conn.close()
    return row["title"] if row else None


def delete_in_transaction(conn, kind: ItemKind, user_id: int, item_id: int) -> dict:
    deleted = conn.execute(
        "DELETE FROM items WHERE id = ? AND user_id = ? AND kind = ?",
        (item_id, user_id, kind.name),
    )
    if not deleted.rowcount:
        return {"success": False}
    db._forget_stored_text(conn, user_id, kind.write_ops, item_id)
    db.drop_reply_changes(conn, user_id, kind.name, item_id)
    return {"success": True}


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
    cur = conn.execute(
        "DELETE FROM items WHERE user_id = ? AND kind = ?", (user_id, kind.name)
    )
    db._forget_stored_text(conn, user_id, kind.write_ops)
    db.drop_reply_changes(conn, user_id, kind.name)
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
    """Combine vector similarity with word matching."""
    query_vector = validate_embedding_vector(query_embedding)
    if not model:
        raise ValueError("Embedding model is required.")
    if not 1 <= limit <= 100:
        raise db.InvalidInput("Search limit must be between 1 and 100.")

    conn = db.get_connection()
    try:
        rows = _rows_for_search(conn, kind, user_id)
        stored = conn.execute(
            """SELECT v.item_id, v.content_hash, v.vector
                 FROM item_vectors AS v
                 JOIN items AS t ON t.id = v.item_id
                WHERE t.user_id = ? AND t.kind = ?
                  AND v.model = ? AND v.dimensions = ?""",
            (user_id, kind.name, model, len(query_vector)),
        ).fetchall()
    finally:
        conn.close()

    # A vector counts only if it was made from the item's current text.
    hashes = {row["id"]: note_content_hash(row["title"], row["content"]) for row in rows}
    current = [v for v in stored if v["content_hash"] == hashes.get(v["item_id"])]
    similarities = dict(
        zip(
            (v["item_id"] for v in current),
            vectors.cosine_similarities(query_vector, [v["vector"] for v in current]),
        )
    )
    keyword_scores = search_text.keyword_scores(rows, keyword)
    ranked = []
    for row in rows:
        similarity = similarities.get(row["id"])
        word_score = keyword_scores.get(row["id"], 0)
        if not search_text.is_relevant(similarity, word_score):
            continue
        semantic_score = (similarity + 1) / 2 if similarity is not None else 0
        ranked.append((0.7 * semantic_score + 0.3 * word_score, row))
    ranked.sort(key=lambda result: (-result[0], result[1]["id"]))
    return [dict(row) for _, row in ranked[:limit]]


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
    """Store an owned item's vector, if the item still has the embedded text."""
    vector = validate_embedding_vector(embedding)
    if not model or not content_hash:
        raise ValueError("Embedding model and content hash are required.")

    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT title, content FROM items WHERE id = ? AND user_id = ? AND kind = ?",
                (item_id, user_id, kind.name),
            ).fetchone()
            if row is None or note_content_hash(row["title"], row["content"]) != content_hash:
                return False  # missing, not owned, or changed: its own job re-embeds it
            conn.execute(
                """INSERT INTO item_vectors
                       (item_id, model, dimensions, content_hash, vector)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(item_id) DO UPDATE SET
                       model = excluded.model,
                       dimensions = excluded.dimensions,
                       content_hash = excluded.content_hash,
                       vector = excluded.vector""",
                (item_id, model, len(vector), content_hash, vectors.pack(vector)),
            )
            conn.execute("DELETE FROM item_embedding_jobs WHERE item_id = ?", (item_id,))
            return True
    finally:
        conn.close()
