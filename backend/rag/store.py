"""The RAG database: the source of truth for documents. Only this service opens it."""

from __future__ import annotations

import os

from backend import sqlcipher

DB_PATH = os.getenv("RAG_DB_PATH", "rag.db")


class InvalidInput(ValueError):
    """Bad input, with a message the user can read (INVALID_ARGUMENT)."""


class NotFound(Exception):
    """No such document for this user (NOT_FOUND)."""


def get_connection():
    return sqlcipher.connect(DB_PATH)


def read(work):
    conn = get_connection()
    try:
        return work(conn)
    finally:
        conn.close()


def write(work):
    """Run `work(conn)` in one write transaction, taken before it reads."""
    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return work(conn)
    finally:
        conn.close()


def init_db() -> None:
    from backend.rag import documents

    write(documents.create_tables)
