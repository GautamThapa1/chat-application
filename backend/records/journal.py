"""Journal entries in records: create, read, search, edit, delete.

Every write takes an idempotency key (store.write) and every query is scoped
by user_id. An edit or delete names the version it was read at; a newer entry
answers StaleVersion, except an edit that is already applied (a retry).
Vectors come from the caller (records calls no outside API).
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

from backend.records import search, store

CATEGORIES = ("work", "personal")
MAX_TAGS = 5
MAX_TAG_CHARS = 40
MAX_TITLE_CHARS = 200
MAX_CONTENT_CHARS = 10_000
EDITABLE = ("title", "content", "event_date", "category", "tags")
STALE_ENTRY = "This entry changed since you opened it. The list now shows the latest version."
FUTURE = "A journal date cannot be in the future."


def create_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS journal_entries (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            title           TEXT NOT NULL,
            content         TEXT NOT NULL,
            event_date      TEXT NOT NULL,
            category        TEXT NOT NULL CHECK (category IN ('work', 'personal')),
            tags            TEXT NOT NULL DEFAULT '[]',
            conversation_id INTEGER,
            created_at      INTEGER NOT NULL
        )
    """)
    conn.execute("""CREATE INDEX IF NOT EXISTS journal_by_date
                    ON journal_entries(user_id, event_date)""")
    store.add_source_column(conn, "journal_entries")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS journal_vectors (
            entry_id     INTEGER PRIMARY KEY
                         REFERENCES journal_entries(id) ON DELETE CASCADE,
            content_hash TEXT NOT NULL,
            model        TEXT NOT NULL,
            dimensions   INTEGER NOT NULL,
            vector       BLOB NOT NULL
        )
    """)


def validate_fields(raw: dict, timezone: str | None = None) -> dict:
    """The five editable fields, cleaned; a timezone also refuses future dates."""
    cleaned = {}
    for name, limit in (("title", MAX_TITLE_CHARS), ("content", MAX_CONTENT_CHARS)):
        value = raw.get(name)
        if not isinstance(value, str) or not value.strip():
            raise store.InvalidInput(f"The {name} must not be empty.")
        if len(value.strip()) > limit:
            raise store.InvalidInput(f"The {name} must be at most {limit} characters.")
        cleaned[name] = value.strip()
    try:
        day = date.fromisoformat(str(raw.get("event_date")))
    except ValueError:
        raise store.InvalidInput("The date must look like 2026-12-04.") from None
    if timezone is not None and day > _today(timezone):
        raise store.InvalidInput(FUTURE)
    cleaned["event_date"] = day.isoformat()
    if raw.get("category") not in CATEGORIES:
        raise store.InvalidInput("The category must be work or personal.")
    cleaned["category"] = raw["category"]
    tags = raw.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise store.InvalidInput("Tags must be a list of words.")
    names = (tag.strip().lower()[:MAX_TAG_CHARS] for tag in tags)
    cleaned["tags"] = list(dict.fromkeys(name for name in names if name))[:MAX_TAGS]
    return cleaned


def _today(timezone: str) -> date:
    try:
        zone = ZoneInfo(timezone)
    except (KeyError, ValueError):
        zone = ZoneInfo("UTC")
    return datetime.now(zone).date()


def version_of(entry: dict) -> str:
    """Changes whenever any editable field does (same as chat's entry_version)."""
    text = json.dumps([entry[name] for name in EDITABLE], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _entry(row) -> dict:
    entry = {name: row[name] for name in (
        "id", "title", "content", "event_date", "category", "conversation_id", "created_at")}
    entry["tags"] = json.loads(row["tags"])
    entry["version"] = version_of(entry)
    return entry


def _get(conn, user_id: int, entry_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM journal_entries WHERE id = ? AND user_id = ?",
                       (entry_id, user_id)).fetchone()
    return None if row is None else _entry(row)


def create(user_id: int, fields: dict, key: str, conversation_id: int | None = None,
           timezone: str | None = None, *, source_hash: str = "") -> dict:
    clean = store.normalised(validate_fields(fields, timezone), fields)

    def work(conn):
        entry_id = conn.execute(
            """INSERT INTO journal_entries (user_id, title, content, event_date, category,
                   tags, conversation_id, source_hash, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, clean["title"], clean["content"], clean["event_date"],
             clean["category"], json.dumps(clean["tags"]), conversation_id, source_hash,
             int(time.time()))).lastrowid
        return _get(conn, user_id, entry_id)

    return store.write(user_id, key, work)


def saved_from(user_id: int, conversation_id: int, source_hash: str) -> list[int]:
    """Entries still saved from one message of a chat (its source hash)."""
    return store.saved_from(user_id, "journal_entries", conversation_id, source_hash)


def get_entries(user_id: int, ids: list[int]) -> list[dict]:
    """The user's entries among `ids`, in that order."""
    def work(conn):
        found = (_get(conn, user_id, entry_id) for entry_id in ids)
        return [entry for entry in found if entry is not None]

    return store.read(work)


def list_page(user_id: int, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
    if not 1 <= limit <= 100:
        raise store.InvalidInput("Limit must be between 1 and 100.")
    if offset < 0:
        raise store.InvalidInput("Offset cannot be negative.")

    def work(conn):
        rows = conn.execute(
            """SELECT * FROM journal_entries WHERE user_id = ?
                ORDER BY event_date DESC, id DESC LIMIT ? OFFSET ?""",
            (user_id, limit, offset)).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM journal_entries WHERE user_id = ?",
                             (user_id,)).fetchone()[0]
        return [_entry(row) for row in rows], total

    return store.read(work)


def update(user_id: int, entry_id: int, fields: dict, version: str, key: str,
           timezone: str | None = None) -> dict:
    clean = validate_fields(fields, timezone)

    def work(conn):
        entry = _get(conn, user_id, entry_id)
        if entry is None:
            raise store.NotFound("Journal entry not found.")
        if {name: entry[name] for name in EDITABLE} == clean:
            return entry  # already applied
        if entry["version"] != version:
            raise store.StaleVersion(STALE_ENTRY)
        conn.execute(
            """UPDATE journal_entries SET title = ?, content = ?, event_date = ?,
                   category = ?, tags = ? WHERE id = ? AND user_id = ?""",
            (clean["title"], clean["content"], clean["event_date"], clean["category"],
             json.dumps(clean["tags"]), entry_id, user_id))
        return _get(conn, user_id, entry_id)

    return store.write(user_id, key, work)


def delete(user_id: int, entry_id: int, version: str, key: str) -> dict:
    def work(conn):
        entry = _get(conn, user_id, entry_id)
        if entry is None:
            raise store.NotFound("Journal entry not found.")
        if entry["version"] != version:
            raise store.StaleVersion(STALE_ENTRY)
        conn.execute("DELETE FROM journal_entries WHERE id = ? AND user_id = ?",
                     (entry_id, user_id))  # its vector goes with it (cascade)
        return {"deleted": entry_id}

    return store.write(user_id, key, work)


def clear(user_id: int, key: str) -> dict:
    return store.write(user_id, key, lambda conn: {"deleted_count": conn.execute(
        "DELETE FROM journal_entries WHERE user_id = ?", (user_id,)).rowcount})


def upsert_vector(user_id: int, entry_id: int, content_hash: str, model: str,
                  vector: list[float]) -> bool:
    """Store an entry's vector; False if the entry is gone or changed since
    `content_hash` was computed (a stale vector is never kept)."""
    clean = search.clean_vector(vector)

    def work(conn):
        with conn:
            entry = _get(conn, user_id, entry_id)
            if entry is None or search.content_hash(
                    entry["title"], entry["content"]) != content_hash:
                return False
            conn.execute(
                """INSERT INTO journal_vectors (entry_id, content_hash, model, dimensions, vector)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(entry_id) DO UPDATE SET content_hash = excluded.content_hash,
                       model = excluded.model, dimensions = excluded.dimensions,
                       vector = excluded.vector""",
                (entry_id, content_hash, model, len(clean), search.pack(clean)))
            return True

    return store.read(work)


def search_ids(user_id: int, start: date | None, end: date | None, category: str = "",
               topic: str = "", topic_vector: list[float] | None = None,
               model: str = "") -> list[int]:
    """Every matching entry id: best topic match first, else newest first.

    With a topic, entries that cannot be compared by meaning (no current
    vector, or no topic vector) follow the ranked ones, so they are still read.
    """
    sql, args = "SELECT * FROM journal_entries WHERE user_id = ?", [user_id]
    for clause, value in (("event_date >= ?", start and start.isoformat()),
                          ("event_date <= ?", end and end.isoformat()),
                          ("category = ?", category)):
        if value:
            sql += f" AND {clause}"
            args.append(value)
    sql += " ORDER BY event_date DESC, id DESC"

    def work(conn):
        rows = [_entry(row) for row in conn.execute(sql, args).fetchall()]
        stored = []
        if topic.strip() and topic_vector:
            stored = conn.execute(
                """SELECT v.entry_id, v.content_hash, v.vector FROM journal_vectors AS v
                     JOIN journal_entries AS e ON e.id = v.entry_id
                    WHERE e.user_id = ? AND v.model = ? AND v.dimensions = ?""",
                (user_id, model, len(topic_vector))).fetchall()
        return rows, stored

    rows, stored = store.read(work)
    if not topic.strip():
        return [row["id"] for row in rows]
    hashes = {r["id"]: search.content_hash(r["title"], r["content"]) for r in rows}
    current = [v for v in stored if v["content_hash"] == hashes.get(v["entry_id"])]
    similarities = {}
    if current:
        similarities = dict(zip(
            (v["entry_id"] for v in current),
            search.cosine_similarities(search.clean_vector(topic_vector),
                                       [v["vector"] for v in current])))
    ranked, unindexed = [], []
    for row in rows:  # already newest first, which breaks ties
        similarity = similarities.get(row["id"])
        word = search.keyword_score(topic, row["title"],
                                    f"{row['content']}\n{' '.join(row['tags'])}")
        if not search.is_relevant(similarity, word):
            if similarity is None:
                unindexed.append(row["id"])
            continue
        meaning = (similarity + 1) / 2 if similarity is not None else 0
        ranked.append((0.7 * meaning + 0.3 * word, row["id"]))
    ranked.sort(key=lambda pair: -pair[0])
    return [entry_id for _, entry_id in ranked] + unindexed


def vectors_needed(model: str, limit: int = 20) -> list[dict]:
    """Entries (any user) whose vector for `model` is missing or older than their text."""
    def work(conn):
        rows = conn.execute(
            """SELECT e.id, e.user_id, e.title, e.content, v.content_hash, v.model
                 FROM journal_entries AS e LEFT JOIN journal_vectors AS v ON v.entry_id = e.id
                ORDER BY e.id""").fetchall()
        jobs = []
        for row in rows:
            current = search.content_hash(row["title"], row["content"])
            if row["model"] == model and row["content_hash"] == current:
                continue
            jobs.append({"user_id": row["user_id"], "entry_id": row["id"],
                         "title": row["title"], "content": row["content"],
                         "content_hash": current})
            if len(jobs) >= limit:
                break
        return jobs

    return store.read(work)
