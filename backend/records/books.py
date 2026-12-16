"""Books the user finished, behind RECORDS_BOOKS_ENABLED (records reads it,
nobody else). When it is off every book call answers TurnedOff."""

from __future__ import annotations

import hashlib
import json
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
    store.add_source_column(conn, "books")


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


STALE_BOOK = "This book changed since you opened it. The list now shows the latest version."
_FIELDS = ("title", "author", "finished_on", "rating")


def version_of(book: dict) -> str:
    """An opaque version: a hash of the editable fields, as trackers do."""
    text = json.dumps({name: book[name] for name in _FIELDS}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _book(row) -> dict:
    book = {name: row[name] for name in (
        "id", "title", "author", "finished_on", "rating", "conversation_id", "created_at")}
    book["version"] = version_of(book)
    return book


def _row(conn, user_id: int, book_id: int):
    row = conn.execute("SELECT * FROM books WHERE id = ? AND user_id = ?",
                       (book_id, user_id)).fetchone()
    if row is None:
        raise store.NotFound("Book not found.")
    return _book(row)


def saved_from(user_id: int, conversation_id: int, source_hash: str) -> list[int]:
    """Books still saved from one message of a chat (its source hash)."""
    _on()
    return store.saved_from(user_id, "books", conversation_id, source_hash)


def get(user_id: int, book_id: int) -> dict:
    """One of the user's books, with its version; NotFound if missing."""
    _on()
    return store.read(lambda conn: _row(conn, user_id, book_id))


def create(user_id: int, fields: dict, key: str, conversation_id: int | None = None,
           timezone: str | None = None, *, source_hash: str = "") -> dict:
    _on()
    clean = store.normalised(validate(fields, timezone), fields)

    def work(conn):
        book_id = conn.execute(
            """INSERT INTO books (user_id, title, author, finished_on, rating,
                   conversation_id, source_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, clean["title"], clean["author"], clean["finished_on"], clean["rating"],
             conversation_id, source_hash, int(time.time()))).lastrowid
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


def update(user_id: int, book_id: int, fields: dict, version: str, key: str,
           timezone: str | None = None) -> dict:
    """The user's own edit, refused if the book changed since `version` was read;
    an edit already applied succeeds as it is."""
    _on()
    clean = validate(fields, timezone)

    def work(conn):
        book = _row(conn, user_id, book_id)
        if {name: book[name] for name in _FIELDS} == clean:
            return book
        if book["version"] != version:
            raise store.StaleVersion(STALE_BOOK)
        conn.execute(
            """UPDATE books SET title = ?, author = ?, finished_on = ?, rating = ?
                WHERE id = ? AND user_id = ?""",
            (clean["title"], clean["author"], clean["finished_on"], clean["rating"],
             book_id, user_id))
        return _row(conn, user_id, book_id)

    return store.write(user_id, key, work)


def delete(user_id: int, book_id: int, version: str, key: str) -> dict:
    _on()

    def work(conn):
        if _row(conn, user_id, book_id)["version"] != version:
            raise store.StaleVersion(STALE_BOOK)
        conn.execute("DELETE FROM books WHERE id = ? AND user_id = ?", (book_id, user_id))
        return {"deleted": book_id}

    return store.write(user_id, key, work)
