"""The uploaded PDFs, so the user can open them. They sit in a file of their own
(rag-files.db): a backup sends a whole database, and indexing changes rag.db on
every pass. Nothing here may stop a document from being searched: a failure is
logged and only means the PDF cannot be viewed."""

from __future__ import annotations

import logging
import os
from collections.abc import Collection

from backend import sqlcipher
from backend.rag import limits

logger = logging.getLogger(__name__)

DB_PATH = os.getenv("RAG_FILES_DB_PATH", "rag-files.db")


def get_connection():
    return sqlcipher.connect(DB_PATH)


def _run(what: str, otherwise, work, write: bool = False):
    try:
        conn = get_connection()
        try:
            if not write:
                return work(conn)
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                return work(conn)
        finally:
            conn.close()
    except Exception as exc:
        logger.warning("Could not %s (%s).", what, type(exc).__name__)
        return otherwise


def init_db() -> None:
    _run("open the file store", None, lambda conn: conn.execute(
        """CREATE TABLE IF NOT EXISTS files (
            document_key TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            data BLOB NOT NULL)"""), write=True)


def keep(user_id: int, document_key: str, data: bytes, instead_of: str = "") -> bool:
    """Keep a document's file. False: there is no room for it, even once the file
    of the document `instead_of` is gone."""
    def work(conn):
        if conn.execute("SELECT 1 FROM files WHERE document_key = ?",
                        (document_key,)).fetchone():
            return True
        # Summed over all users: how much room is left, never whose it is.
        total, own = conn.execute(
            """SELECT COALESCE(SUM(size_bytes), 0),
                      COALESCE(SUM(CASE WHEN user_id = ? THEN size_bytes END), 0)
                 FROM files WHERE document_key != ?""", (user_id, instead_of)).fetchone()
        if own + len(data) > limits.user_file_bytes() \
                or total + len(data) > limits.total_file_bytes():
            return False
        conn.execute("INSERT INTO files VALUES (?, ?, ?, ?)",
                     (document_key, user_id, len(data), data))
        return True

    return _run("keep a file", False, work, write=True)


def read(user_id: int, document_key: str) -> bytes | None:
    row = _run("read a file", None, lambda conn: conn.execute(
        "SELECT data FROM files WHERE document_key = ? AND user_id = ?",
        (document_key, user_id)).fetchone())
    return bytes(row[0]) if row else None


def kept(document_keys: Collection[str]) -> set[str]:
    """Which of these documents have a file."""
    marks = ",".join("?" * len(document_keys))
    return _run("list the files", set(), lambda conn: {row[0] for row in conn.execute(
        f"SELECT document_key FROM files WHERE document_key IN ({marks})",
        list(document_keys))}) if document_keys else set()


def forget(document_key: str) -> None:
    _run("delete a file", None, lambda conn: conn.execute(
        "DELETE FROM files WHERE document_key = ?", (document_key,)), write=True)


def purge(known_keys: Collection[str]) -> int:
    """Delete the files whose document is gone; how many. It writes, and so
    causes a backup, only if there is one."""
    held = _run("list the files", set(), lambda conn: {
        row[0] for row in conn.execute("SELECT document_key FROM files")})
    extra = held - set(known_keys)
    for key in extra:
        forget(key)
    return len(extra)
