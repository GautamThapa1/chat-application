"""Books the user finished, behind RECORDS_BOOKS_ENABLED (records reads it,
nobody else). When it is off every book call answers TurnedOff."""

from __future__ import annotations

import time
from datetime import date

from backend.records import dates, store, types

MAX_TITLE_CHARS = 200
MAX_AUTHOR_CHARS = 120
MAX_LISTED = 100
OFF = "Books are turned off."


class TurnedOff(Exception):
    """Books are switched off (FAILED_PRECONDITION)."""


def create_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS books (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            title           TEXT NOT NULL,
            author          TEXT NOT NULL DEFAULT '',
            finished_on     TEXT NOT NULL,
            rating          INTEGER NOT NULL DEFAULT 0 CHECK (rating BETWEEN 0 AND 5),
            conversation_id INTEGER,
            created_at      INTEGER NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS books_by_day ON books(user_id, finished_on)")


def _on() -> None:
    if not types.books_enabled():
        raise TurnedOff(OFF)


def validate(fields: dict, timezone: str | None = None) -> dict:
    title = " ".join(str(fields.get("title") or "").split())
    if not 1 <= len(title) <= MAX_TITLE_CHARS:
        raise store.InvalidInput(f"The title needs 1 to {MAX_TITLE_CHARS} characters.")
    author = " ".join(str(fields.get("author") or "").split())
    if len(author) > MAX_AUTHOR_CHARS:
        raise store.InvalidInput(f"The author can have at most {MAX_AUTHOR_CHARS} characters.")
    try:
        day = date.fromisoformat(str(fields.get("finished_on") or ""))
    except ValueError:
        raise store.InvalidInput("The date must be YYYY-MM-DD.") from None
    if timezone is not None and day > dates.today(timezone):
        raise store.InvalidInput("A book's date cannot be in the future.")
    rating = fields.get("rating") or 0
    if isinstance(rating, float) and rating.is_integer():
        rating = int(rating)
    if type(rating) is not int or not 0 <= rating <= 5:
        raise store.InvalidInput("The rating must be 1 to 5, or 0 for none.")
    return {"title": title, "author": author, "finished_on": day.isoformat(), "rating": rating}


def _book(row) -> dict:
    return {name: row[name] for name in (
        "id", "title", "author", "finished_on", "rating", "conversation_id", "created_at")}


def create(user_id: int, fields: dict, key: str, conversation_id: int | None = None,
           timezone: str | None = None) -> dict:
    _on()
    clean = store.normalised(validate(fields, timezone), fields)

    def work(conn):
        book_id = conn.execute(
            """INSERT INTO books (user_id, title, author, finished_on, rating,
                   conversation_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (user_id, clean["title"], clean["author"], clean["finished_on"], clean["rating"],
             conversation_id, int(time.time()))).lastrowid
        return _book(conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone())

    return store.write(user_id, key, work)


def list_books(user_id: int, start: date | None = None, end: date | None = None,
               limit: int = MAX_LISTED, offset: int = 0) -> tuple[list[dict], int]:
    """Books newest first (finished_on, then id), and how many match."""
    _on()
    if not 1 <= limit <= MAX_LISTED:
        raise store.InvalidInput(f"Limit must be between 1 and {MAX_LISTED}.")
    if offset < 0:
        raise store.InvalidInput("Offset cannot be negative.")
    where, params = ["user_id = ?"], [user_id]
    if start:
        where, params = [*where, "finished_on >= ?"], [*params, start.isoformat()]
    if end:
        where, params = [*where, "finished_on <= ?"], [*params, end.isoformat()]
    match = " AND ".join(where)

    def work(conn):
        rows = conn.execute(
            f"""SELECT * FROM books WHERE {match}
                 ORDER BY finished_on DESC, id DESC LIMIT ? OFFSET ?""",
            (*params, limit, offset)).fetchall()
        total = conn.execute(f"SELECT COUNT(*) FROM books WHERE {match}", params).fetchone()[0]
        return [_book(row) for row in rows], total

    return store.read(work)


def delete(user_id: int, book_id: int, key: str) -> dict:
    _on()

    def work(conn):
        if not conn.execute("DELETE FROM books WHERE id = ? AND user_id = ?",
                            (book_id, user_id)).rowcount:
            raise store.NotFound("Book not found.")
        return {"deleted": book_id}

    return store.write(user_id, key, work)
