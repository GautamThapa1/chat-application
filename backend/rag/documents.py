"""Users' documents and their passages, in rag.db. Every query here is scoped by
user_id; another user's document is NotFound, like one that does not exist."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from array import array
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from backend.rag import document_text, limits, passages, store
from backend.rag.blocks import flat

MAX_TITLE_CHARS = 120
PAGE = 20
MAX_PAGE = 100
MAX_ATTEMPTS = 5  # texts Gemini refuses; other failures are not counted
_QUOTA_ZONE = ZoneInfo("America/Los_Angeles")  # where Gemini's day ends

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_key TEXT NOT NULL UNIQUE,
        user_id INTEGER NOT NULL,
        title TEXT NOT NULL,
        kind TEXT NOT NULL,
        pages INTEGER NOT NULL,
        size_bytes INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (status IN
            ('uploaded', 'indexing', 'ready', 'no_text', 'failed')),
        content_hash TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        embed_calls INTEGER NOT NULL DEFAULT 0,
        picture_pages INTEGER NOT NULL DEFAULT 0,  -- pages not read: mostly a picture
        UNIQUE (user_id, content_hash))""",
    # document_key and point_id are random: rag.db may come back from a backup,
    # so a counted id could be given out twice and match an old Qdrant point.
    """CREATE TABLE IF NOT EXISTS document_chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        point_id TEXT NOT NULL UNIQUE,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        user_id INTEGER NOT NULL,
        chunk_no INTEGER NOT NULL,
        page INTEGER NOT NULL,
        text TEXT NOT NULL,
        vector BLOB,
        vector_model TEXT,
        indexed INTEGER NOT NULL DEFAULT 0,
        attempts INTEGER NOT NULL DEFAULT 0,
        next_attempt INTEGER NOT NULL DEFAULT 0,
        UNIQUE (document_id, chunk_no))""",
    "CREATE INDEX IF NOT EXISTS document_chunks_user ON document_chunks (user_id)",
    """CREATE TABLE IF NOT EXISTS embed_usage (
        day TEXT NOT NULL,
        user_id INTEGER NOT NULL,
        count INTEGER NOT NULL,  -- indexing calls: the daily limits use these alone
        questions INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (day, user_id))""",
    # Ids that sources in old replies still name.
    """CREATE TABLE IF NOT EXISTS replaced_documents (
        old_id INTEGER PRIMARY KEY,
        user_id INTEGER NOT NULL,
        new_id INTEGER NOT NULL)""",
)

# A new version waits as a row of its own whose `replaces` names the document it
# will take over from; until then no list, count or search shows it.
_SHOWN = "d.replaces IS NULL"

_SELECT = """SELECT d.*,
    (SELECT COUNT(*) FROM document_chunks c WHERE c.document_id = d.id) AS chunks,
    (SELECT COUNT(*) FROM document_chunks c
      WHERE c.document_id = d.id AND c.indexed = 1) AS chunks_done,
    r.id AS new_id, r.status AS new_status,
    (SELECT COUNT(*) FROM document_chunks c WHERE c.document_id = r.id) AS new_chunks,
    (SELECT COUNT(c.vector) FROM document_chunks c WHERE c.document_id = r.id) AS new_done
    FROM documents d LEFT JOIN documents r ON r.replaces = d.id"""
_FIELDS = ("id", "title", "kind", "pages", "size_bytes", "status", "chunks", "chunks_done",
           "created_at", "embed_calls", "document_key", "picture_pages")


def create_tables(conn) -> None:
    for statement in _SCHEMA:
        conn.execute(statement)
    # Files made before the calls were counted gain the columns.
    if _add_column(conn, "documents", "embed_calls"):
        conn.execute("""UPDATE documents SET embed_calls = (
            SELECT COUNT(c.vector) + COALESCE(SUM(c.attempts), 0)
            FROM document_chunks c WHERE c.document_id = documents.id)""")
    _add_column(conn, "embed_usage", "questions")
    _add_column(conn, "documents", "picture_pages")  # 0 for those added before
    _add_column(conn, "documents", "replaces", "INTEGER")
    conn.execute("""CREATE UNIQUE INDEX IF NOT EXISTS documents_replaces
                    ON documents (replaces) WHERE replaces IS NOT NULL""")


def _add_column(conn, table: str, column: str,
                kind: str = "INTEGER NOT NULL DEFAULT 0") -> bool:
    if column in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
        return False
    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    return True


def _document(row) -> dict:
    waiting = None if row["new_id"] is None else {
        "id": row["new_id"], "status": row["new_status"], "chunks": row["new_chunks"],
        "chunks_done": row["new_done"]}
    return {name: row[name] for name in _FIELDS} | {"replacement": waiting}


def _missing(conn, user_id: int, document_id: int) -> store.NotFound:
    replaced = conn.execute("SELECT 1 FROM replaced_documents WHERE old_id = ? AND user_id = ?",
                            (document_id, user_id)).fetchone()
    return store.NotFound("This document was replaced by a newer version." if replaced
                          else "Document not found.")


def _get(conn, user_id: int, document_id: int) -> dict:
    row = conn.execute(f"{_SELECT} WHERE d.id = ? AND d.user_id = ?",
                       (document_id, user_id)).fetchone()
    if row is None:
        raise _missing(conn, user_id, document_id)
    return _document(row)


def _same_content(conn, user_id: int, content_hash: str) -> dict | None:
    row = conn.execute(f"{_SELECT} WHERE d.user_id = ? AND d.content_hash = ?",
                       (user_id, content_hash)).fetchone()
    if row and row["replaces"]:
        raise store.InvalidInput(
            "This file is already being added as a new version of another document.")
    return _document(row) if row else None


def _clean_title(text: str) -> str:
    """One line, with no control or direction-changing characters."""
    text = "".join(" " if ch in "\t\r\n" else ch for ch in text)
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf", "Cs"))
    return " ".join(text.split())[:MAX_TITLE_CHARS].strip()


def _file_title(filename: str) -> str:
    name = re.split(r"[/\\]", filename.replace("\n", "").replace("\r", ""))[-1]
    return _clean_title(name) or "Document"


def _title_after_replace(old_title: str, new_title: str) -> str:
    """A title that is still a file name follows the file; one the user chose stays."""
    is_file_name = old_title.lower().endswith((".pdf", ".txt", ".md"))
    return new_title if is_file_name else old_title


def _hash(data: bytes) -> str:
    if len(data) > limits.max_bytes():
        raise store.InvalidInput("This file is too large.")
    return hashlib.sha256(data).hexdigest()


def _read_file(filename: str, data: bytes) -> tuple[str, int, list[tuple[int, str]], int]:
    """(kind, pages, [(page, passage)], how many pages are pictures that were not read)"""
    kind, pages, blocks = document_text.extract(filename, data)
    pictures = document_text.picture_pages(blocks)
    chunks = passages.split(blocks)
    if len(chunks) > limits.max_chunks():
        # Column names repeated in each passage may be what is too much.
        if kind == "md":
            del blocks
            blocks = document_text.extract(filename, data, tables=False)[2]
        elif kind == "pdf":
            blocks = [(page, flat(found)) for page, found in blocks]
        chunks = passages.split(blocks)
    if len(chunks) > limits.max_chunks():
        raise store.InvalidInput(document_text.TOO_LONG)
    return kind, pages, chunks, pictures


def _check_room(conn, user_id: int, new: int, instead_of: int = 0) -> None:
    """Room for `new` passages, once those of the document `instead_of` (and of a
    version waiting to replace it) are gone."""
    # Counted over all users: how much room is left, never whose it is.
    total, own = conn.execute(
        """SELECT COUNT(*), COALESCE(SUM(c.user_id = ?), 0)
             FROM document_chunks c JOIN documents d ON d.id = c.document_id
            WHERE d.id != ? AND COALESCE(d.replaces, 0) != ?""",
        (user_id, instead_of, instead_of or -1)).fetchone()
    if own + new > limits.max_chunks_per_user():
        raise store.InvalidInput(
            "Your document storage is full. Delete a document to add another.")
    if total + new > limits.max_total_chunks():
        raise store.InvalidInput("Document storage is full.")


def _insert(conn, user_id: int, title: str, kind: str, pages: int, size: int,
            content_hash: str, chunks: list[tuple[int, str]], pictures: int, replaces: int | None = None) -> int:
    document_id = conn.execute(
        """INSERT INTO documents (document_key, user_id, title, kind, pages, size_bytes,
                                  status, content_hash, picture_pages, replaces)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (str(uuid.uuid4()), user_id, title, kind, pages, size,
         "uploaded" if chunks else "no_text", content_hash, pictures, replaces)).lastrowid
    conn.executemany(
        """INSERT INTO document_chunks (point_id, document_id, user_id, chunk_no, page, text)
           VALUES (?, ?, ?, ?, ?, ?)""",
        [(str(uuid.uuid4()), document_id, user_id, number, page, text)
         for number, (page, text) in enumerate(chunks)])
    return document_id


def add(user_id: int, filename: str, data: bytes) -> dict:
    """Store the file's text, or return the document that already has it."""
    content_hash = _hash(data)
    existing = store.read(lambda conn: _same_content(conn, user_id, content_hash))
    if existing is not None:
        return existing
    kind, pages, chunks, pictures = _read_file(filename, data)

    def work(conn):
        found = _same_content(conn, user_id, content_hash)
        if found is not None:  # uploaded twice at once
            return found
        owned = conn.execute(f"SELECT COUNT(*) FROM documents d WHERE user_id = ? AND {_SHOWN}",
                             (user_id,)).fetchone()[0]
        if owned >= limits.max_per_user():
            raise store.InvalidInput(
                f"You have reached the limit of {limits.max_per_user()} documents.")
        _check_room(conn, user_id, len(chunks))
        return _get(conn, user_id, _insert(conn, user_id, _file_title(filename), kind, pages,
                                           len(data), content_hash, chunks, pictures))

    return store.write(work)


def replace(user_id: int, document_id: int, filename: str,
            data: bytes) -> tuple[dict, str, list[str]]:
    """Queue a newer version of a document; the old one answers until that is
    ready. One that answers nothing (not `ready`) is replaced at once. Returns
    (the document to show, the new version's key, the keys of what was removed)."""
    content_hash = _hash(data)

    def check(conn) -> tuple[dict, str | None]:
        """(the document, the key of this same file if it is waiting already)"""
        old = _get(conn, user_id, document_id)
        same = conn.execute("""SELECT id, document_key, replaces FROM documents
                               WHERE user_id = ? AND content_hash = ?""",
                            (user_id, content_hash)).fetchone()
        if same is None:
            return old, None
        if same["id"] == document_id:
            raise store.InvalidInput("This is the same file.")
        if same["replaces"] != document_id:
            raise store.InvalidInput("You already have this file in another document.")
        return old, same["document_key"]

    old, waiting = store.read(check)
    if waiting:  # the request was sent twice
        return old, waiting, []
    kind, pages, chunks, pictures = _read_file(filename, data)
    if not chunks:
        raise store.InvalidInput(
            "No text was found in this file, so the current version was kept.")

    def work(conn):
        old, waiting = check(conn)
        if waiting:
            return old, waiting, []
        _check_room(conn, user_id, len(chunks), document_id)
        removed = _delete_version(conn, document_id)
        new_id = _insert(conn, user_id,
                         _title_after_replace(old["title"], _file_title(filename)),
                         kind, pages, len(data), content_hash, chunks, pictures, document_id)
        # A passage with the same words keeps its vector: no call to Gemini.
        conn.execute(
            """UPDATE document_chunks AS n SET (vector, vector_model) = (
                 SELECT o.vector, o.vector_model FROM document_chunks o
                  WHERE o.document_id = ? AND o.text = n.text AND o.vector IS NOT NULL LIMIT 1)
               WHERE n.document_id = ?""", (document_id, new_id))
        new_key = _get(conn, user_id, new_id)["document_key"]
        shown = document_id
        if old["status"] != "ready":
            removed.append(_take_over(conn, new_id))
            shown = new_id
        return _get(conn, user_id, shown), new_key, removed

    return store.write(work)


def _delete_version(conn, document_id: int) -> list[str]:
    """Drop the version waiting to replace this document, if any; its key."""
    return [row[0] for row in conn.execute(
        "DELETE FROM documents WHERE replaces = ? RETURNING document_key", (document_id,)).fetchall()]


def _take_over(conn, new_id: int) -> str:
    """The waiting version becomes the document; the key of the old one."""
    old = conn.execute("""SELECT o.id, o.user_id, o.title, o.document_key,
                                 n.title AS new_title FROM documents o
                          JOIN documents n ON n.replaces = o.id WHERE n.id = ?""",
                       (new_id,)).fetchone()
    conn.execute("UPDATE replaced_documents SET new_id = ? WHERE new_id = ?", (new_id, old["id"]))
    conn.execute("INSERT INTO replaced_documents VALUES (?, ?, ?)",
                 (old["id"], old["user_id"], new_id))
    # The title may have been changed while the new version waited.
    conn.execute("UPDATE documents SET replaces = NULL, title = ? WHERE id = ?",
                 (_title_after_replace(old["title"], old["new_title"]), new_id))
    conn.execute("DELETE FROM documents WHERE id = ?", (old["id"],))
    return old["document_key"]


def list_documents(user_id: int, query: str = "", limit: int = PAGE,
                   offset: int = 0) -> tuple[list[dict], int]:
    """(one page, newest first; how many match). `query` is part of a title."""
    escaped = re.sub(r"([\\%_])", r"\\\1", query.strip())
    where, values = f"{_SHOWN} AND d.user_id = ? AND d.title LIKE ? ESCAPE '\\'", (user_id, f"%{escaped}%")

    def work(conn):
        rows = conn.execute(f"{_SELECT} WHERE {where} ORDER BY d.id DESC LIMIT ? OFFSET ?",
                            (*values, min(max(limit, 1), MAX_PAGE), max(offset, 0))).fetchall()
        total = conn.execute(f"SELECT COUNT(*) FROM documents d WHERE {where}",
                             values).fetchone()[0]
        return [_document(row) for row in rows], total

    return store.read(work)


def rename(user_id: int, document_id: int, title: str) -> dict:
    title = _clean_title(title)
    if not title:
        raise store.InvalidInput("Give the document a title.")

    def work(conn):
        conn.execute("UPDATE documents SET title = ? WHERE id = ? AND user_id = ?",
                     (title, document_id, user_id))
        return _get(conn, user_id, document_id)

    return store.write(work)


def delete(user_id: int, document_id: int) -> list[str]:
    """Remove the document, its passages and a version waiting to replace it;
    returns their keys. Given a waiting version's id, removes only that."""
    def work(conn):
        row = conn.execute("SELECT document_key FROM documents WHERE id = ? AND user_id = ?",
                           (document_id, user_id)).fetchone()
        if row is None:
            raise _missing(conn, user_id, document_id)
        removed = _delete_version(conn, document_id)
        conn.execute("DELETE FROM documents WHERE id = ? AND user_id = ?",
                     (document_id, user_id))
        conn.execute("DELETE FROM replaced_documents WHERE new_id = ? AND user_id = ?",
                     (document_id, user_id))
        return [row["document_key"], *removed]

    return store.write(work)


def retry(user_id: int, document_id: int) -> dict:
    """Queue a failed document again; any other is returned as it is."""
    def work(conn):
        if _get(conn, user_id, document_id)["status"] == "failed":
            conn.execute("""UPDATE document_chunks SET attempts = 0, next_attempt = 0
                            WHERE document_id = ? AND user_id = ? AND indexed = 0""",
                         (document_id, user_id))
            conn.execute("UPDATE documents SET status = 'uploaded' WHERE id = ? AND user_id = ?",
                         (document_id, user_id))
        return _get(conn, user_id, document_id)

    return store.write(work)


def passage(user_id: int, document_id: int, chunk_no: int) -> dict:
    def work(conn):
        row = conn.execute(
            """SELECT c.document_id, c.chunk_no, c.page, d.title, c.text, d.document_key
               FROM document_chunks c JOIN documents d ON d.id = c.document_id
               WHERE c.document_id = ? AND c.chunk_no = ? AND d.user_id = ?""",
            (document_id, chunk_no, user_id)).fetchone()
        if row is None:
            raise _missing(conn, user_id, document_id)
        return dict(row)

    return store.read(work)


# ---------- Answering ----------

_PASSAGE = """SELECT c.point_id, c.document_id, c.chunk_no, c.page, d.title, c.text
              FROM document_chunks c JOIN documents d ON d.id = c.document_id"""


def document_key(user_id: int, document_id: int) -> str:
    return file_ref(user_id, document_id)[0]


def file_ref(user_id: int, document_id: int) -> tuple[str, str]:
    """(key, title) of the user's document."""
    doc = store.read(lambda conn: _get(conn, user_id, document_id))
    return doc["document_key"], doc["title"]


def keys() -> set[str]:
    """The key of every document, of all users (to clean the file store)."""
    return {row[0] for row in store.read(
        lambda conn: conn.execute("SELECT document_key FROM documents").fetchall())}


def ready_passages(user_id: int, document_id: int = 0) -> list[dict]:
    """Every passage of the user's ready documents, or of one (0: all)."""
    return [dict(row) for row in store.read(lambda conn: conn.execute(
        f"""{_PASSAGE} WHERE {_SHOWN} AND d.user_id = ? AND d.status = 'ready' AND (? = 0 OR d.id = ?)
            ORDER BY c.document_id, c.chunk_no""",
        (user_id, document_id, document_id)).fetchall())]


def pending(user_id: int, document_id: int = 0) -> int:
    """How many of these documents are still waiting or being indexed."""
    return store.read(lambda conn: conn.execute(
        f"""SELECT COUNT(*) FROM documents d WHERE {_SHOWN} AND user_id = ? AND (? = 0 OR id = ?)
           AND status IN ('uploaded', 'indexing')""",
        (user_id, document_id, document_id)).fetchone()[0])


def titles(user_id: int, limit: int = 30) -> list[str]:
    """The user's document titles, newest first (the router reads them each turn)."""
    return [row[0] for row in store.read(lambda conn: conn.execute(
        f"SELECT title FROM documents d WHERE {_SHOWN} AND user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit)).fetchall())]


def read_in_order(user_id: int, document_id: int, from_chunk: int, max_chars: int) -> dict:
    """Whole passages from `from_chunk` on, as many as fit (at least one)."""
    def work(conn):
        doc = _get(conn, user_id, document_id)
        rows = conn.execute(
            f"{_PASSAGE} WHERE d.id = ? AND d.user_id = ? AND c.chunk_no >= ? ORDER BY c.chunk_no",
            (document_id, user_id, from_chunk)).fetchall()
        return doc, rows

    doc, rows = store.read(work)
    chosen, size = [], 0
    for row in rows:
        size += len(row["text"])
        if chosen and size > max_chars:
            break
        chosen.append(dict(row))
    return {"title": doc["title"], "pages": doc["pages"], "total_chunks": doc["chunks"],
            "passages": chosen}


# ---------- Indexing (the worker's side: every user's passages) ----------

def quota_day(now: float) -> str:
    return datetime.fromtimestamp(now, _QUOTA_ZONE).date().isoformat()


def _count_embed(conn, day: str, user_id: int, chunk_id: int) -> None:
    """One indexing call Gemini answered, for the user's day and the document."""
    conn.execute("""UPDATE documents SET embed_calls = embed_calls + 1
                    WHERE id = (SELECT document_id FROM document_chunks WHERE id = ?)""",
                 (chunk_id,))
    conn.execute("""INSERT INTO embed_usage (day, user_id, count) VALUES (?, ?, 1)
                    ON CONFLICT (day, user_id) DO UPDATE SET count = count + 1""",
                 (day, user_id))


def count_question(user_id: int, day: str) -> None:
    """One question embedded. Apart from indexing: it uses up none of its limits."""
    store.write(lambda conn: conn.execute(
        """INSERT INTO embed_usage (day, user_id, count, questions) VALUES (?, ?, 0, 1)
           ON CONFLICT (day, user_id) DO UPDATE SET questions = questions + 1""",
        (day, user_id)))


def usage(day: str, days: int = 1) -> dict:
    """What each user stores and the embedding calls they made in the `days` days
    ending on `day`: counts, never titles. A user with either is listed."""
    since = (date.fromisoformat(day) - timedelta(days=days - 1)).isoformat()

    def work(conn):
        users: dict[int, dict] = {}

        def add(rows):
            for row in rows:
                blank = {"user_id": row["user_id"], "documents": 0, "chunks": 0, "bytes": 0,
                         "index_embeds": 0, "question_embeds": 0}
                users.setdefault(row["user_id"], blank).update(dict(row))

        add(conn.execute(
            """SELECT user_id, SUM(d.replaces IS NULL) AS documents, SUM(size_bytes) AS bytes,
                      (SELECT COUNT(*) FROM document_chunks c WHERE c.user_id = d.user_id) AS chunks
                 FROM documents d GROUP BY user_id""").fetchall())
        add(conn.execute(
            """SELECT user_id, SUM(count) AS index_embeds, SUM(questions) AS question_embeds
                 FROM embed_usage WHERE day BETWEEN ? AND ? GROUP BY user_id""",
            (since, day)).fetchall())
        indexed, asked = conn.execute(
            """SELECT COALESCE(SUM(count), 0), COALESCE(SUM(questions), 0)
                 FROM embed_usage WHERE day = ?""", (day,)).fetchone()
        waiting = conn.execute(
            """SELECT COUNT(*) FROM document_chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.vector IS NULL AND d.status != 'failed'""").fetchone()[0]
        return {"users": [users[user_id] for user_id in sorted(users)], "waiting": waiting,
                "embeds_today": indexed, "questions_today": asked}
    return store.read(work)


def next_to_embed(model: str, limit: int, day: str, now: int) -> list[dict]:
    """The next passages without a vector of this model, users taking turns,
    within what the day's limits leave to each user and to all."""
    def work(conn):
        used = dict(conn.execute("SELECT user_id, count FROM embed_usage WHERE day = ?",
                                 (day,)).fetchall())
        room = min(limit, limits.embeds_per_day() - sum(used.values()))
        if room <= 0:
            return []
        rows = conn.execute(
            """SELECT * FROM (
                 SELECT c.id, c.document_id, c.user_id, c.chunk_no, c.text, d.title,
                        ROW_NUMBER() OVER (PARTITION BY c.user_id
                                           ORDER BY c.document_id, c.chunk_no) AS turn
                 FROM document_chunks c JOIN documents d ON d.id = c.document_id
                 WHERE (c.vector IS NULL OR c.vector_model != ?)
                   AND c.attempts < ? AND c.next_attempt <= ? AND d.status != 'failed')
               WHERE turn <= ? ORDER BY turn, user_id""",
            (model, MAX_ATTEMPTS, now, room)).fetchall()
        allowed = limits.user_embeds_per_day()
        return [dict(row) for row in rows
                if row["turn"] <= allowed - used.get(row["user_id"], 0)][:room]

    return store.read(work)


def save_vector(chunk_id: int, user_id: int, vector: list[float], model: str, day: str) -> bool:
    """Keep the vector and count the call. False if the passage is gone."""
    def work(conn):
        _count_embed(conn, day, user_id, chunk_id)
        found = conn.execute(
            """UPDATE document_chunks SET vector = ?, vector_model = ?, indexed = 0
               WHERE id = ?""", (array("f", vector).tobytes(), model, chunk_id)).rowcount
        conn.execute("""UPDATE documents SET status = 'indexing' WHERE status = 'uploaded'
                        AND id = (SELECT document_id FROM document_chunks WHERE id = ?)""",
                     (chunk_id,))
        return found > 0

    return store.write(work)


def fail_chunk(chunk_id: int, next_attempt: int, day: str) -> None:
    """Gemini refused this text. After MAX_ATTEMPTS its document has failed,
    unless it was ready before (a new model): keywords still find that one."""
    def work(conn):
        row = conn.execute(
            """UPDATE document_chunks SET attempts = attempts + 1, next_attempt = ?
               WHERE id = ? RETURNING attempts, document_id, user_id""",
            (next_attempt, chunk_id)).fetchone()
        if row is None:
            return
        _count_embed(conn, day, row["user_id"], chunk_id)
        if row["attempts"] >= MAX_ATTEMPTS:
            conn.execute("""UPDATE documents SET status = 'failed'
                            WHERE id = ? AND status != 'ready'""", (row["document_id"],))

    store.write(work)


def next_to_index(model: str, limit: int) -> list[dict]:
    """Passages whose vector is not in Qdrant yet. A waiting version's come once it
    has them all: sooner, they would take the old one's places among the hits."""
    rows = store.read(lambda conn: conn.execute(
        """SELECT c.id, c.point_id, c.user_id, c.chunk_no, c.vector, d.document_key
           FROM document_chunks c JOIN documents d ON d.id = c.document_id
           WHERE c.indexed = 0 AND c.vector IS NOT NULL AND c.vector_model = ?
             AND (d.replaces IS NULL OR NOT EXISTS (
                   SELECT 1 FROM document_chunks o WHERE o.document_id = d.id
                      AND (o.vector IS NULL OR o.vector_model != ?)))
           ORDER BY c.id LIMIT ?""", (model, model, limit)).fetchall())
    return [dict(row) | {"vector": array("f", row["vector"]).tolist()} for row in rows]


def mark_indexed(chunk_ids: list[int]) -> tuple[int, list[str]]:
    """Note that Qdrant holds these; a document with all of them is ready, and
    takes the place of the one it replaces. Returns how many still exist, and
    the keys of the documents replaced."""
    def work(conn):
        marks = ",".join("?" * len(chunk_ids))
        found = conn.execute(f"UPDATE document_chunks SET indexed = 1 WHERE id IN ({marks})",
                             chunk_ids).rowcount
        conn.execute(
            f"""UPDATE documents SET status = 'ready' WHERE status IN ('uploaded', 'indexing')
                AND id IN (SELECT document_id FROM document_chunks WHERE id IN ({marks}))
                AND NOT EXISTS (SELECT 1 FROM document_chunks c
                                WHERE c.document_id = documents.id AND c.indexed = 0)""",
            chunk_ids)
        done = conn.execute(
            f"""SELECT id FROM documents WHERE replaces IS NOT NULL AND status = 'ready'
                AND id IN (SELECT document_id FROM document_chunks WHERE id IN ({marks}))""",
            chunk_ids).fetchall()
        return found, [_take_over(conn, row[0]) for row in done]

    return store.write(work)


def compare_points(stored: set[str], model: str) -> list[str]:
    """Given the points Qdrant holds: queue the passages it lacks, and return the
    points to delete (no such passage, or another model's vector)."""
    def work(conn):
        rows = conn.execute("SELECT id, point_id, indexed, vector_model FROM document_chunks"
                            ).fetchall()
        current = {row["point_id"] for row in rows if row["vector_model"] == model}
        conn.executemany("UPDATE document_chunks SET indexed = 0 WHERE id = ?",
                         [(row["id"],) for row in rows
                          if row["indexed"] and row["point_id"] not in (stored & current)])
        return sorted(stored - current)

    return store.write(work)
