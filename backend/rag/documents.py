"""Users' documents and their passages, in rag.db. Every query here is scoped by
user_id; another user's document is NotFound, like one that does not exist."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid

from backend.llm.chunking import split_text
from backend.rag import document_text, limits, store

MAX_TITLE_CHARS = 120
PAGE = 20
MAX_PAGE = 100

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
)

_SELECT = """SELECT d.*,
    (SELECT COUNT(*) FROM document_chunks c WHERE c.document_id = d.id) AS chunks,
    (SELECT COUNT(*) FROM document_chunks c
      WHERE c.document_id = d.id AND c.indexed = 1) AS chunks_done
    FROM documents d"""
_FIELDS = ("id", "title", "kind", "pages", "size_bytes", "status", "chunks", "chunks_done",
           "created_at")


def create_tables(conn) -> None:
    for statement in _SCHEMA:
        conn.execute(statement)


def _document(row) -> dict:
    return {name: row[name] for name in _FIELDS}


def _get(conn, user_id: int, document_id: int) -> dict:
    row = conn.execute(f"{_SELECT} WHERE d.id = ? AND d.user_id = ?",
                       (document_id, user_id)).fetchone()
    if row is None:
        raise store.NotFound("Document not found.")
    return _document(row)


def _same_content(conn, user_id: int, content_hash: str) -> dict | None:
    row = conn.execute(f"{_SELECT} WHERE d.user_id = ? AND d.content_hash = ?",
                       (user_id, content_hash)).fetchone()
    return _document(row) if row else None


def _clean_title(text: str) -> str:
    """One line, with no control or direction-changing characters."""
    text = "".join(" " if ch in "\t\r\n" else ch for ch in text)
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf", "Cs"))
    return " ".join(text.split())[:MAX_TITLE_CHARS].strip()


def _file_title(filename: str) -> str:
    name = re.split(r"[/\\]", filename.replace("\n", "").replace("\r", ""))[-1]
    return _clean_title(name) or "Document"


def add(user_id: int, filename: str, data: bytes) -> dict:
    """Store the file's text, or return the document that already has it."""
    if len(data) > limits.max_bytes():
        raise store.InvalidInput("This file is too large.")
    content_hash = hashlib.sha256(data).hexdigest()
    existing = store.read(lambda conn: _same_content(conn, user_id, content_hash))
    if existing is not None:
        return existing
    kind, pages, texts = document_text.extract(filename, data)
    chunks = [(page, chunk) for page, text in texts
              for chunk in split_text(text, limits.CHUNK_CHARS, limits.CHUNK_OVERLAP)]
    if len(chunks) > limits.max_chunks():
        raise store.InvalidInput(document_text.TOO_LONG)

    def work(conn):
        found = _same_content(conn, user_id, content_hash)
        if found is not None:  # uploaded twice at once
            return found
        owned = conn.execute("SELECT COUNT(*) FROM documents WHERE user_id = ?",
                             (user_id,)).fetchone()[0]
        if owned >= limits.max_per_user():
            raise store.InvalidInput(
                f"You have reached the limit of {limits.max_per_user()} documents.")
        used = conn.execute("SELECT COUNT(*) FROM document_chunks WHERE user_id = ?",
                            (user_id,)).fetchone()[0]
        if used + len(chunks) > limits.max_chunks_per_user():
            raise store.InvalidInput(
                "Your document storage is full. Delete a document to add another.")
        # Counted over all users: how much room is left, never whose it is.
        total = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
        if total + len(chunks) > limits.max_total_chunks():
            raise store.InvalidInput("Document storage is full.")
        document_id = conn.execute(
            """INSERT INTO documents (document_key, user_id, title, kind, pages, size_bytes,
                                      status, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (str(uuid.uuid4()), user_id, _file_title(filename), kind, pages, len(data),
             "uploaded" if chunks else "no_text", content_hash)).lastrowid
        conn.executemany(
            """INSERT INTO document_chunks (point_id, document_id, user_id, chunk_no, page, text)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(str(uuid.uuid4()), document_id, user_id, number, page, text)
             for number, (page, text) in enumerate(chunks)])
        return _get(conn, user_id, document_id)

    return store.write(work)


def list_documents(user_id: int, query: str = "", limit: int = PAGE,
                   offset: int = 0) -> tuple[list[dict], int]:
    """(one page, newest first; how many match). `query` is part of a title."""
    escaped = re.sub(r"([\\%_])", r"\\\1", query.strip())
    where, values = "d.user_id = ? AND d.title LIKE ? ESCAPE '\\'", (user_id, f"%{escaped}%")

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


def delete(user_id: int, document_id: int) -> str:
    """Remove the document and its passages; returns its key."""
    def work(conn):
        row = conn.execute("SELECT document_key FROM documents WHERE id = ? AND user_id = ?",
                           (document_id, user_id)).fetchone()
        if row is None:
            raise store.NotFound("Document not found.")
        conn.execute("DELETE FROM documents WHERE id = ? AND user_id = ?",
                     (document_id, user_id))
        return row["document_key"]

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
    row = store.read(lambda conn: conn.execute(
        """SELECT c.document_id, c.chunk_no, c.page, d.title, c.text
           FROM document_chunks c JOIN documents d ON d.id = c.document_id
           WHERE c.document_id = ? AND c.chunk_no = ? AND d.user_id = ?""",
        (document_id, chunk_no, user_id)).fetchone())
    if row is None:
        raise store.NotFound("Document not found.")
    return dict(row)
