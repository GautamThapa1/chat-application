"""Journal entries, the drafts that change them, and journal question state.

An entry is an `items` row of kind "journal" plus a `journal_details` row.
Nothing creates, edits or deletes an entry except a confirmed draft. Every
query filters by `user_id`.
"""

import hashlib
import json
from datetime import date

from backend.service import db, search_text, text_items, vectors
from backend.embeddings import note_content_hash, validate_embedding_vector

JOURNAL = text_items.JOURNAL
CATEGORIES = ("work", "personal")
MAX_TAGS = 5
MAX_TAG_CHARS = 40
MAX_TITLE_CHARS = 200
MAX_CONTENT_CHARS = 10_000
EDITABLE = ("title", "content", "event_date", "category", "tags")


def create_tables(conn) -> None:
    """Create the journal tables inside init_db()'s transaction."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS journal_details (
            item_id    INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
            event_date TEXT NOT NULL,
            category   TEXT NOT NULL CHECK (category IN ('work', 'personal')),
            tags       TEXT NOT NULL DEFAULT '[]'
        )
    """)


def validate_fields(raw: dict) -> dict:
    """The five editable fields, cleaned; raises InvalidInput."""
    cleaned = {}
    for name, limit in (("title", MAX_TITLE_CHARS), ("content", MAX_CONTENT_CHARS)):
        value = raw.get(name)
        if not isinstance(value, str) or not value.strip():
            raise db.InvalidInput(f"The {name} must not be empty.")
        if len(value.strip()) > limit:
            raise db.InvalidInput(f"The {name} must be at most {limit} characters.")
        cleaned[name] = value.strip()
    try:
        cleaned["event_date"] = date.fromisoformat(str(raw.get("event_date"))).isoformat()
    except ValueError:
        raise db.InvalidInput("The date must look like 2026-12-04.") from None
    if raw.get("category") not in CATEGORIES:
        raise db.InvalidInput("The category must be work or personal.")
    cleaned["category"] = raw["category"]
    tags = raw.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise db.InvalidInput("Tags must be a list of words.")
    names = (tag.strip().lower()[:MAX_TAG_CHARS] for tag in tags)
    cleaned["tags"] = list(dict.fromkeys(name for name in names if name))[:MAX_TAGS]
    return cleaned


_SELECT = """SELECT t.id, t.title, t.content, t.created_at,
                    d.event_date, d.category, d.tags
               FROM items AS t JOIN journal_details AS d ON d.item_id = t.id
              WHERE t.user_id = ? AND t.kind = 'journal'"""


def _entry(row) -> dict:
    return {**dict(row), "tags": json.loads(row["tags"])}


def _get(conn, user_id: int, entry_id: int) -> dict | None:
    row = conn.execute(_SELECT + " AND t.id = ?", (user_id, entry_id)).fetchone()
    return None if row is None else _entry(row)


def _read(work):
    conn = db.get_connection()
    try:
        return work(conn)
    finally:
        conn.close()


def _write(work):
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return work(conn)
    finally:
        conn.close()


def save_entry(conn, user_id: int, fields: dict) -> int:
    clean = validate_fields(fields)
    item_id = text_items.save_in_transaction(
        conn, JOURNAL, user_id, clean["title"], clean["content"]
    )["id"]
    conn.execute(
        """INSERT INTO journal_details (item_id, event_date, category, tags)
           VALUES (?, ?, ?, ?)""",
        (item_id, clean["event_date"], clean["category"], json.dumps(clean["tags"])),
    )
    return item_id


def get_entry(user_id: int, entry_id: int) -> dict | None:
    return _read(lambda conn: _get(conn, user_id, entry_id))


def get_entries(user_id: int, ids: list[int]) -> list[dict]:
    """The user's entries among `ids`, in that order."""
    def work(conn):
        found = (_get(conn, user_id, entry_id) for entry_id in ids)
        return [entry for entry in found if entry is not None]

    return _read(work)


def entry_version(entry: dict) -> str:
    """Changes whenever any editable field does."""
    text = json.dumps([entry[name] for name in EDITABLE], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def update_in_transaction(conn, user_id: int, entry_id: int, changes: dict) -> dict | None:
    entry = _get(conn, user_id, entry_id)
    if entry is None:
        return None
    clean = validate_fields({**entry, **changes})
    if (clean["title"], clean["content"]) != (entry["title"], entry["content"]):
        text_items.update_in_transaction(
            conn, JOURNAL, user_id, entry_id, clean["title"], clean["content"]
        )
    conn.execute(
        """UPDATE journal_details SET event_date = ?, category = ?, tags = ?
            WHERE item_id = ?""",
        (clean["event_date"], clean["category"], json.dumps(clean["tags"]), entry_id),
    )
    return _get(conn, user_id, entry_id)


def update_entry(user_id: int, entry_id: int, changes: dict) -> dict | None:
    return _write(lambda conn: update_in_transaction(conn, user_id, entry_id, changes))


def delete_entry(user_id: int, entry_id: int) -> bool:
    return text_items.delete(JOURNAL, user_id, entry_id)


def matching_ids(
    user_id: int,
    start: date | None,
    end: date | None,
    category: str = "",
    topic: str = "",
    query_vector: list[float] | None = None,
    model: str = "",
) -> list[int]:
    """Every matching entry id: best topic match first, else newest first."""
    sql, args = _SELECT, [user_id]
    for clause, value in (
        ("d.event_date >= ?", start and start.isoformat()),
        ("d.event_date <= ?", end and end.isoformat()),
        ("d.category = ?", category),
    ):
        if value:
            sql += f" AND {clause}"
            args.append(value)
    sql += " ORDER BY d.event_date DESC, t.id DESC"

    def work(conn):
        rows = [_entry(row) for row in conn.execute(sql, args).fetchall()]
        stored = []
        if topic.strip() and query_vector:
            stored = conn.execute(
                """SELECT v.item_id, v.content_hash, v.vector FROM item_vectors AS v
                     JOIN items AS t ON t.id = v.item_id
                    WHERE t.user_id = ? AND t.kind = 'journal'
                      AND v.model = ? AND v.dimensions = ?""",
                (user_id, model, len(query_vector)),
            ).fetchall()
        return rows, stored

    rows, stored = _read(work)
    if not topic.strip():
        return [row["id"] for row in rows]
    hashes = {r["id"]: note_content_hash(r["title"], r["content"]) for r in rows}
    current = [v for v in stored if v["content_hash"] == hashes.get(v["item_id"])]
    similarities = {}
    if current:
        similarities = dict(zip(
            (v["item_id"] for v in current),
            vectors.cosine_similarities(
                validate_embedding_vector(query_vector), [v["vector"] for v in current]
            ),
        ))
    words = search_text.keyword_scores(
        [{**r, "content": f"{r['content']}\n{' '.join(r['tags'])}"} for r in rows], topic
    )
    ranked = []
    for row in rows:  # already newest first, which breaks ties
        similarity = similarities.get(row["id"])
        word = words.get(row["id"], 0)
        if not search_text.is_relevant(similarity, word):
            continue
        meaning = (similarity + 1) / 2 if similarity is not None else 0
        ranked.append((0.7 * meaning + 0.3 * word, row["id"]))
    ranked.sort(key=lambda pair: -pair[0])
    return [entry_id for _, entry_id in ranked]
