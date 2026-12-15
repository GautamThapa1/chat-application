"""Notes and memories (plan 2b): ported from chat's text_items.py.

Both live in `items`, told apart by `kind`; every query filters by `user_id` and
`kind`. Writes run once per (user, key) through `run_idempotent`, a port of
chat's `api_idempotency` runner: a key reused for other arguments is refused, and
the tables keep chat's columns, so chat's rows import unchanged. Vectors are
made outside (records calls no outside API): the web app claims embedding jobs
and stores each vector as the item's user.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

from backend.records import search as text_search
from backend.records import store

KINDS = ("note", "memory")
# Retry payloads name the id field as chat did, so imported hashes still match.
_ID_FIELD = {"note": "note_id", "memory": "memory_id"}
_WRITE_OPS = {"note": ("save_note", "update_note"), "memory": ("save_memory", "update_memory")}
_CLEAR_OPS = {"note": "clear_notes", "memory": "clear_memories"}  # chat's names
# Every operation an item or task write stores (the import copies these rows).
ITEM_OPERATIONS = (
    "save_note", "update_note", "delete_note", "clear_notes",
    "save_memory", "update_memory", "delete_memory", "clear_memories",
    "create_task", "update_task", "edit_task", "complete_task", "reopen_task",
    "delete_task", "clear_tasks",
)
# Turn-keyed creates (`turn:<hash>:<slot>`) are deleted, not blanked, with their item.
TURN_KEY_PREFIX = "turn:"
CHANGED_SINCE = "It was changed since, so it was not undone."
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


class IdempotencyConflict(store.InvalidInput):
    """A retry key was reused for another operation or other arguments."""


class IdempotencyInProgress(Exception):
    """The same request is still being processed (UNAVAILABLE)."""


def embedding_model() -> str:
    """The model name only: which vectors are current (records embeds nothing)."""
    return os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def _kind(kind: str) -> str:
    if kind not in KINDS:
        raise store.InvalidInput("The kind must be note or memory.")
    return kind


def _text(title: str, content: str) -> tuple[str, str]:
    if not isinstance(title, str) or not title.strip():
        raise store.InvalidInput("The title must not be empty.")
    if not isinstance(content, str) or not content.strip():
        raise store.InvalidInput("The content must not be empty.")
    return title, content


def create_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS items (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL,
            kind       TEXT NOT NULL CHECK (kind IN ('note', 'memory')),
            title      TEXT NOT NULL,
            content    TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS items_by_user ON items (user_id, kind, id)")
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
            user_id         INTEGER NOT NULL,
            attempts        INTEGER NOT NULL DEFAULT 0,
            next_attempt_at INTEGER NOT NULL DEFAULT 0,
            last_error      TEXT,
            lease_owner     TEXT,
            lease_until     INTEGER NOT NULL DEFAULT 0
        )
    """)
    # Chat's api_idempotency, for item and task writes (journal and trackers keep
    # store.idempotency_keys).
    conn.execute("""
        CREATE TABLE IF NOT EXISTS api_idempotency (
            user_id         INTEGER NOT NULL,
            idempotency_key TEXT NOT NULL,
            operation       TEXT NOT NULL,
            payload_hash    TEXT NOT NULL,
            status          TEXT NOT NULL CHECK (status IN ('processing', 'completed')),
            response_json   TEXT,
            lease_until     INTEGER NOT NULL DEFAULT 0,
            created_at      INTEGER NOT NULL,
            updated_at      INTEGER NOT NULL,
            PRIMARY KEY (user_id, idempotency_key)
        )
    """)
    reconcile_jobs(conn)


# --------------------------------------------------------------------------- #
# Retried writes
# --------------------------------------------------------------------------- #
def _payload_hash(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_idempotent(user_id: int, key: str, operation: str, payload: dict, execute) -> dict:
    """Run `execute(conn)` once per (user, key) and keep its first answer.

    A processing row is claimed in the write transaction; a crash rolls the
    claim back with the write, and a concurrent caller waits for the answer."""
    key = (key or "").strip()
    if not key or len(key) > 128:
        raise store.InvalidInput("Idempotency key must contain 1 to 128 characters.")
    payload_hash = _payload_hash(payload)
    for _ in range(100):
        now = int(time.time())
        conn = store.get_connection()
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    """SELECT operation, payload_hash, status, response_json, lease_until
                         FROM api_idempotency WHERE user_id = ? AND idempotency_key = ?""",
                    (user_id, key)).fetchone()
                if row is not None:
                    if row["operation"] != operation or row["payload_hash"] != payload_hash:
                        raise IdempotencyConflict(
                            "Idempotency key is already used for a different operation "
                            "or payload.")
                    if row["status"] == "completed":
                        return json.loads(row["response_json"])
                    if row["lease_until"] > now:
                        conn.rollback()
                        wait = True
                    else:
                        wait = False
                else:
                    conn.execute(
                        """INSERT INTO api_idempotency
                               (user_id, idempotency_key, operation, payload_hash, status,
                                response_json, lease_until, created_at, updated_at)
                           VALUES (?, ?, ?, ?, 'processing', NULL, ?, ?, ?)""",
                        (user_id, key, operation, payload_hash, now + 30, now, now))
                    wait = False
                if not wait:
                    response = execute(conn)
                    conn.execute(
                        """UPDATE api_idempotency
                              SET status = 'completed', response_json = ?, lease_until = 0,
                                  updated_at = ?
                            WHERE user_id = ? AND idempotency_key = ?""",
                        (json.dumps(response, sort_keys=True), int(time.time()), user_id, key))
                    return response
        finally:
            conn.close()
        time.sleep(0.05)
    raise IdempotencyInProgress("The same idempotent request is still being processed.")


def stored_answer(user_id: int, key: str) -> dict | None:
    row = store.read(lambda conn: conn.execute(
        "SELECT response_json FROM api_idempotency WHERE user_id = ? AND idempotency_key = ?",
        (user_id, key)).fetchone())
    return None if row is None or row["response_json"] is None else json.loads(
        row["response_json"])


def forget_stored_text(conn, user_id: int, operations: tuple[str, ...],
                       entity_id: int | None = None) -> None:
    """Blank the text stored retry answers copied from deleted items; drop the
    turn keys that made them, so asking again creates the item again."""
    marks = ",".join("?" for _ in operations)
    rows = conn.execute(
        f"""SELECT idempotency_key, response_json FROM api_idempotency
             WHERE user_id = ? AND operation IN ({marks}) AND response_json IS NOT NULL""",
        (user_id, *operations)).fetchall()
    for row in rows:
        stored = json.loads(row["response_json"])
        if entity_id is not None and stored.get("id") != entity_id:
            continue
        if row["idempotency_key"].startswith(TURN_KEY_PREFIX):
            conn.execute("DELETE FROM api_idempotency WHERE user_id = ? AND idempotency_key = ?",
                         (user_id, row["idempotency_key"]))
            continue
        for record in (stored, stored.get("before")):
            if isinstance(record, dict):
                for field in ("title", "content"):
                    if field in record:
                        record[field] = ""
        conn.execute(
            "UPDATE api_idempotency SET response_json = ? WHERE user_id = ? AND idempotency_key = ?",
            (json.dumps(stored, sort_keys=True), user_id, row["idempotency_key"]))


def drop_reply_changes(conn, user_id: int, kind: str, item_id: int | None = None) -> None:
    """Forget the lasting Undo cards of an item (no id: of every item of the
    kind): it changed or went, so their `before` must not be written back.
    Call it inside the transaction that changes the item (turn_creates.py)."""
    if item_id is None:
        conn.execute("DELETE FROM reply_changes WHERE user_id = ? AND kind = ?", (user_id, kind))
    else:
        conn.execute("DELETE FROM reply_changes WHERE user_id = ? AND kind = ? AND item_id = ?",
                     (user_id, kind, item_id))


def check_expected(expected: dict | None, current: dict) -> None:
    """Refuse an Undo whose item no longer holds what the change wrote
    (`expected` is the card's `undo.after`); None checks nothing."""
    if expected is None:
        return
    if any((expected.get(f) or "") != (current.get(f) or "") for f in ("title", "content")):
        raise store.StaleVersion(CHANGED_SINCE)


# --------------------------------------------------------------------------- #
# Embedding queue
# --------------------------------------------------------------------------- #
def queue_embedding(conn, item_id: int, user_id: int, *, reset_attempts: bool = True) -> None:
    if reset_attempts:
        conn.execute(
            """INSERT INTO item_embedding_jobs (item_id, user_id) VALUES (?, ?)
               ON CONFLICT(item_id) DO UPDATE SET user_id = excluded.user_id, attempts = 0,
                   next_attempt_at = 0, last_error = NULL""",
            (item_id, user_id))
    else:
        conn.execute("INSERT OR IGNORE INTO item_embedding_jobs (item_id, user_id) VALUES (?, ?)",
                     (item_id, user_id))


def reconcile_jobs(conn) -> None:
    """Queue items whose model or text changed since they were indexed."""
    model = embedding_model()
    rows = conn.execute(
        """SELECT t.id, t.user_id, t.title, t.content, v.model, v.content_hash
             FROM items AS t LEFT JOIN item_vectors AS v ON v.item_id = t.id""").fetchall()
    for row in rows:
        if row["model"] == model and row["content_hash"] == text_search.content_hash(
                row["title"], row["content"]):
            continue
        queue_embedding(conn, row["id"], row["user_id"], reset_attempts=False)


def claim_jobs(limit: int, lease_owner: str) -> list[dict]:
    """Claim due jobs (leased for 300 s); each carries its item's kind and text."""
    if not 1 <= limit <= 100:
        raise store.InvalidInput("Embedding batch size must be between 1 and 100.")
    conn = store.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            conn.execute("""UPDATE item_embedding_jobs SET lease_owner = NULL, lease_until = 0
                             WHERE lease_until > 0 AND lease_until <= ?""", (now,))
            rows = conn.execute(
                """SELECT t.id, t.user_id, t.kind, t.title, t.content
                     FROM item_embedding_jobs AS j
                     JOIN items AS t ON t.id = j.item_id AND t.user_id = j.user_id
                    WHERE j.next_attempt_at <= ?
                      AND (j.lease_owner IS NULL OR j.lease_until <= ? OR j.lease_owner = ?)
                    ORDER BY j.next_attempt_at, j.item_id LIMIT ?""",
                (now, now, lease_owner or "", limit)).fetchall()
            conn.executemany(
                "UPDATE item_embedding_jobs SET lease_owner = ?, lease_until = ? WHERE item_id = ?",
                [(lease_owner, now + 300, row["id"]) for row in rows])
            return [dict(row) for row in rows]
    finally:
        conn.close()


def record_failure(item_id: int, error: str) -> None:
    def work(conn):
        row = conn.execute("SELECT attempts FROM item_embedding_jobs WHERE item_id = ?",
                           (item_id,)).fetchone()
        if row is None:
            return
        attempts = row["attempts"] + 1
        conn.execute(
            """UPDATE item_embedding_jobs SET attempts = ?, next_attempt_at = ?, last_error = ?,
                   lease_owner = NULL, lease_until = 0 WHERE item_id = ?""",
            (attempts, int(time.time()) + min(3600, 2 ** min(attempts, 12)),
             (error or "error")[:100], item_id))
    _write(work)


def store_embedding(kind: str, user_id: int, item_id: int, vector: list[float], model: str,
                    content_hash: str) -> bool:
    """Store an owned item's vector if it still has the embedded text."""
    _kind(kind)
    vector = text_search.clean_vector(vector)
    if not model or not content_hash:
        raise store.InvalidInput("Embedding model and content hash are required.")

    def work(conn):
        row = conn.execute(
            "SELECT title, content FROM items WHERE id = ? AND user_id = ? AND kind = ?",
            (item_id, user_id, kind)).fetchone()
        if row is None or text_search.content_hash(row["title"], row["content"]) != content_hash:
            return False  # missing, not owned, or changed: its own job re-embeds it
        conn.execute(
            """INSERT INTO item_vectors (item_id, model, dimensions, content_hash, vector)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(item_id) DO UPDATE SET model = excluded.model,
                   dimensions = excluded.dimensions, content_hash = excluded.content_hash,
                   vector = excluded.vector""",
            (item_id, model, len(vector), content_hash, text_search.pack(vector)))
        conn.execute("DELETE FROM item_embedding_jobs WHERE item_id = ?", (item_id,))
        return True

    return _write(work)


def _write(work):
    conn = store.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return work(conn)
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #
def _result(item_id: int, title: str, content: str) -> dict:
    return {"id": item_id, "title": title, "content": content, "created_at": ""}


def save_in_transaction(conn, kind: str, user_id: int, title: str, content: str) -> dict:
    item_id = conn.execute(
        "INSERT INTO items (user_id, kind, title, content) VALUES (?, ?, ?, ?)",
        (user_id, kind, title, content)).lastrowid
    queue_embedding(conn, item_id, user_id)
    return _result(item_id, title, content)


def save_request(kind: str, user_id: int, title: str, content: str) -> tuple:
    """(operation, payload, execute) of a save, for run_idempotent or a turn create."""
    _kind(kind)
    _text(title, content)
    return (_WRITE_OPS[kind][0], {"title": title, "content": content},
            lambda conn: save_in_transaction(conn, kind, user_id, title, content))


def save(kind: str, user_id: int, title: str, content: str, key: str) -> dict:
    return run_idempotent(user_id, key, *save_request(kind, user_id, title, content))


def update_in_transaction(conn, kind: str, user_id: int, item_id: int, title: str,
                          content: str, expected: dict | None = None) -> dict:
    """Replace an item's text; `before` holds what it replaced, for an Undo."""
    old = conn.execute(
        "SELECT title, content FROM items WHERE id = ? AND user_id = ? AND kind = ?",
        (item_id, user_id, kind)).fetchone()
    if old is None:
        return {"found": False}
    check_expected(expected, {"title": old["title"], "content": old["content"]})
    conn.execute("UPDATE items SET title = ?, content = ? WHERE id = ? AND user_id = ? AND kind = ?",
                 (title, content, item_id, user_id, kind))
    # An earlier reply's Undo card would write back text this replaced.
    drop_reply_changes(conn, user_id, kind, item_id)
    conn.execute("DELETE FROM item_vectors WHERE item_id = ?", (item_id,))
    queue_embedding(conn, item_id, user_id)
    return {"found": True, **_result(item_id, title, content),
            "before": {"title": old["title"], "content": old["content"]}}


def update(kind: str, user_id: int, item_id: int, title: str, content: str, key: str,
           expected: dict | None = None) -> dict:
    _kind(kind)
    _text(title, content)
    payload = {_ID_FIELD[kind]: item_id, "title": title, "content": content}
    if expected is not None:
        payload["expected"] = expected
    return run_idempotent(user_id, key, _WRITE_OPS[kind][1], payload,
                          lambda conn: update_in_transaction(
                              conn, kind, user_id, item_id, title, content, expected))


def delete_in_transaction(conn, kind: str, user_id: int, item_id: int) -> dict:
    deleted = conn.execute("DELETE FROM items WHERE id = ? AND user_id = ? AND kind = ?",
                           (item_id, user_id, kind))
    if not deleted.rowcount:
        return {"success": False}
    forget_stored_text(conn, user_id, _WRITE_OPS[kind], item_id)
    drop_reply_changes(conn, user_id, kind, item_id)
    return {"success": True}


def delete(kind: str, user_id: int, item_id: int, key: str) -> dict:
    _kind(kind)
    return run_idempotent(user_id, key, f"delete_{kind}", {_ID_FIELD[kind]: item_id},
                          lambda conn: delete_in_transaction(conn, kind, user_id, item_id))


def clear(kind: str, user_id: int, key: str) -> dict:
    """Delete every item of this kind for the user (a confirmed delete-all card)."""
    _kind(kind)

    def execute(conn) -> dict:
        count = conn.execute("DELETE FROM items WHERE user_id = ? AND kind = ?",
                             (user_id, kind)).rowcount
        forget_stored_text(conn, user_id, _WRITE_OPS[kind])
        drop_reply_changes(conn, user_id, kind)
        return {"deleted_count": count}

    return run_idempotent(user_id, key, _CLEAR_OPS[kind], {}, execute)


# --------------------------------------------------------------------------- #
# Reads
# --------------------------------------------------------------------------- #
def get(kind: str, user_id: int, item_id: int) -> dict | None:
    _kind(kind)
    row = store.read(lambda conn: conn.execute(
        "SELECT id, title, content, created_at FROM items WHERE id = ? AND user_id = ? AND kind = ?",
        (item_id, user_id, kind)).fetchone())
    return None if row is None else {**dict(row), "created_at": str(row["created_at"] or "")}


def list_page(kind: str, user_id: int, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
    _kind(kind)
    if not 1 <= limit <= 100:
        raise store.InvalidInput("Limit must be between 1 and 100.")
    if offset < 0:
        raise store.InvalidInput("Offset cannot be negative.")

    def work(conn):
        rows = conn.execute(
            """SELECT id, title, content, created_at FROM items WHERE user_id = ? AND kind = ?
                ORDER BY id DESC LIMIT ? OFFSET ?""", (user_id, kind, limit, offset)).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM items WHERE user_id = ? AND kind = ?",
                             (user_id, kind)).fetchone()[0]
        return [{**dict(r), "created_at": str(r["created_at"] or "")} for r in rows], total

    return store.read(work)


def search(kind: str, user_id: int, keyword: str, query_vector: list[float] | None = None,
           model: str = "", limit: int = 20) -> list[dict]:
    """Keyword search, or hybrid (0.7 vector + 0.3 words) when a vector is given.
    A blank keyword lists every note; memories refuse it."""
    _kind(kind)
    keyword = (keyword or "").strip()
    if not 1 <= limit <= 100:
        raise store.InvalidInput("Search limit must be between 1 and 100.")

    def rows_of(conn):
        return [{**dict(r), "created_at": str(r["created_at"] or "")} for r in conn.execute(
            """SELECT id, title, content, created_at FROM items WHERE user_id = ? AND kind = ?
                ORDER BY id""", (user_id, kind)).fetchall()]

    if not query_vector:
        if not keyword and kind == "memory":
            raise store.InvalidInput("Keyword cannot be blank.")
        rows = store.read(rows_of)
        return rows if not keyword else text_search.rank_by_keywords(rows, keyword)
    vector = text_search.clean_vector(query_vector)
    if not model:
        raise store.InvalidInput("Embedding model is required.")

    def work(conn):
        stored = conn.execute(
            """SELECT v.item_id, v.content_hash, v.vector FROM item_vectors AS v
                 JOIN items AS t ON t.id = v.item_id
                WHERE t.user_id = ? AND t.kind = ? AND v.model = ? AND v.dimensions = ?""",
            (user_id, kind, model, len(vector))).fetchall()
        return rows_of(conn), stored

    rows, stored = store.read(work)
    hashes = {row["id"]: text_search.content_hash(row["title"], row["content"]) for row in rows}
    current = [v for v in stored if v["content_hash"] == hashes.get(v["item_id"])]
    similarities = dict(zip((v["item_id"] for v in current),
                            text_search.cosine_similarities(vector, [v["vector"] for v in current])))
    scores = text_search.keyword_scores(rows, keyword)
    ranked = []
    for row in rows:
        similarity, words = similarities.get(row["id"]), scores.get(row["id"], 0)
        if not text_search.is_relevant(similarity, words):
            continue
        semantic = (similarity + 1) / 2 if similarity is not None else 0
        ranked.append((0.7 * semantic + 0.3 * words, row))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return [row for _, row in ranked[:limit]]
