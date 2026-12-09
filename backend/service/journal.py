"""Journal entries, the drafts that change them, and journal question state.

An entry is an `items` row of kind "journal" plus a `journal_details` row.
Nothing creates, edits or deletes an entry except a confirmed draft or the
user's own edit or delete from the sidebar (never the model). Every
query filters by `user_id`.
"""

import hashlib
import json
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

from backend.service import db, search_text, text_items, vectors
from backend.embeddings import note_content_hash, validate_embedding_vector

JOURNAL = text_items.JOURNAL
CATEGORIES = ("work", "personal")
MAX_TAGS = 5
MAX_TAG_CHARS = 40
MAX_TITLE_CHARS = 200
MAX_CONTENT_CHARS = 10_000
DRAFT_TTL_SECONDS = 24 * 3600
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
    # A change waiting for the user. A dismissed proposal is kept (without its
    # text) so the same event is not offered again in that chat.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS journal_drafts (
            draft_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            conversation_id INTEGER NOT NULL,
            action          TEXT NOT NULL CHECK (action IN ('create', 'edit', 'delete')),
            entry_id        INTEGER,
            base_version    TEXT NOT NULL DEFAULT '',
            title           TEXT NOT NULL,
            content         TEXT NOT NULL,
            event_date      TEXT NOT NULL,
            category        TEXT NOT NULL,
            tags            TEXT NOT NULL DEFAULT '[]',
            status          TEXT NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'dismissed')),
            expires_at      INTEGER NOT NULL,
            anchor          INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (conversation_id, user_id)
                REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE
        )
    """)
    # The last message before the turn that made the draft.
    if "anchor" not in db._table_columns(conn, "journal_drafts"):
        conn.execute(
            "ALTER TABLE journal_drafts ADD COLUMN anchor INTEGER NOT NULL DEFAULT 0")
    # The chat's latest journal question, for "more" and follow-ups. IDs and
    # the user's own questions only; entry text is re-read from the entries.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS journal_questions (
            conversation_id INTEGER PRIMARY KEY,
            user_id         INTEGER NOT NULL,
            state           TEXT NOT NULL,
            FOREIGN KEY (conversation_id, user_id)
                REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE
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


def list_entries(user_id: int, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
    """A page of the user's entries, newest event date first, and how many there are."""
    if not 1 <= limit <= 100:
        raise db.InvalidInput("Limit must be between 1 and 100.")
    if offset < 0:
        raise db.InvalidInput("Offset cannot be negative.")

    def work(conn):
        rows = conn.execute(
            _SELECT + " ORDER BY d.event_date DESC, t.id DESC LIMIT ? OFFSET ?",
            (user_id, limit, offset),
        ).fetchall()
        total = conn.execute(
            "SELECT COUNT(*) FROM items WHERE user_id = ? AND kind = 'journal'", (user_id,)
        ).fetchone()[0]
        return [_entry(row) for row in rows], total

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


def _delete(conn, user_id: int, entry_id: int) -> bool:
    if not text_items.delete_in_transaction(conn, JOURNAL, user_id, entry_id)["success"]:
        return False
    # Drafts about the entry hold copies of its text.
    conn.execute(
        "DELETE FROM journal_drafts WHERE user_id = ? AND entry_id = ?",
        (user_id, entry_id),
    )
    return True


def delete_entry(user_id: int, entry_id: int) -> bool:
    return _write(lambda conn: _delete(conn, user_id, entry_id))


def clear_entries_idempotent(
    user_id: int, idempotency_key: str, *, confirmation: tuple[int, str | None] | None = None,
) -> dict:
    """Delete the user's whole journal: every entry (details go by cascade),
    every journal draft (they copy entry text) and the saved journal questions
    (their entry ids would point at nothing).

    Runs only with the user's "Delete all" on a card (clear_cards.confirm)."""
    if confirmation is None or not idempotency_key:
        raise ValueError("Clearing the journal needs a confirmation and an idempotency key.")

    def execute(conn) -> dict:
        db._consume_confirmation(conn, user_id, "clear_journal", confirmation)
        deleted = text_items.clear_in_transaction(conn, JOURNAL, user_id)
        conn.execute("DELETE FROM journal_drafts WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM journal_questions WHERE user_id = ?", (user_id,))
        return {"deleted_count": deleted}

    return db.run_idempotent_request(user_id, idempotency_key, "clear_journal", {}, execute)


STALE_ENTRY = "This entry changed since you opened it. The list now shows the latest version."


def update_entry_checked(
    user_id: int, entry_id: int, fields: dict, version: str
) -> dict | None:
    """The user's own edit from the sidebar; None if there is no such entry.

    Refused if the entry changed since `version` was read, unless it already
    holds exactly these fields (a retried request)."""
    clean = validate_fields(fields)
    _refuse_future(user_id, clean["event_date"])

    def work(conn):
        entry = _get(conn, user_id, entry_id)
        if entry is None:
            return None
        if validate_fields(entry) == clean:
            return entry
        if entry_version(entry) != version:
            raise db.StaleVersion(STALE_ENTRY)
        return update_in_transaction(
            conn, user_id, entry_id, {name: clean[name] for name in EDITABLE})

    return _write(work)


def delete_entry_checked(user_id: int, entry_id: int, version: str) -> bool:
    """The user's own delete from the sidebar; False if there is no such entry."""
    def work(conn):
        entry = _get(conn, user_id, entry_id)
        if entry is None:
            return False
        if entry_version(entry) != version:
            raise db.StaleVersion(STALE_ENTRY)
        return _delete(conn, user_id, entry_id)

    return _write(work)


# --------------------------------------------------------------------------- #
# Drafts
# --------------------------------------------------------------------------- #
_DRAFT = """SELECT * FROM journal_drafts
             WHERE user_id = ? AND status = 'pending' AND expires_at > ?"""


def _draft(conn, row) -> dict:
    draft = {name: row[name] for name in (
        "draft_id", "conversation_id", "action", "entry_id", "title", "content",
        "event_date", "category")}
    draft["tags"] = json.loads(row["tags"])
    if row["action"] == "edit":
        entry = _get(conn, row["user_id"], row["entry_id"])
        draft["before"] = entry and {name: entry[name] for name in EDITABLE}
        # Opened for the user to edit by hand: the card starts in its editor.
        draft["unchanged"] = draft["before"] == {name: draft[name] for name in EDITABLE}
    return draft


def create_draft(
    user_id: int,
    conversation_id: int,
    action: str,
    fields: dict,
    entry_id: int | None = None,
    base_version: str = "",
    regenerating: bool = False,
    anchor: int = 0,
    reusable: list[int] | None = None,
) -> dict:
    """A pending draft. `regenerating` re-offers a dismissed event, and refuses
    one that is already an entry. `reusable` limits which earlier drafts a
    proposal may change (an edit leaves the old ones until it succeeds)."""
    clean = validate_fields(fields)
    tags = json.dumps(clean["tags"])
    values = (clean["title"], clean["content"], clean["event_date"], clean["category"], tags)

    def work(conn):
        now = int(time.time())
        conn.execute("DELETE FROM journal_drafts WHERE expires_at <= ?", (now,))
        if action == "create" and regenerating:
            saved = conn.execute(
                _SELECT + " AND d.event_date = ?", (user_id, clean["event_date"])
            ).fetchall()
            if any(r["title"].casefold() == clean["title"].casefold() for r in saved):
                raise db.InvalidInput("This entry is already saved. Say so.")
        if action == "create":
            rows = conn.execute(
                """SELECT * FROM journal_drafts
                    WHERE user_id = ? AND conversation_id = ? AND action = 'create'
                      AND event_date = ?""",
                (user_id, conversation_id, clean["event_date"]),
            ).fetchall()
            for row in rows:
                if row["title"].casefold() != clean["title"].casefold():
                    continue
                if reusable is not None and row["draft_id"] not in reusable:
                    continue
                if row["status"] == "dismissed":
                    if regenerating:
                        conn.execute(
                            "DELETE FROM journal_drafts WHERE draft_id = ?",
                            (row["draft_id"],))
                        continue
                    raise db.InvalidInput(
                        "The user already dismissed this entry. Do not offer it again."
                    )
                # A correction of the same event: the draft takes the new words.
                conn.execute(
                    """UPDATE journal_drafts SET title = ?, content = ?,
                           category = ?, tags = ?, expires_at = ?
                        WHERE draft_id = ?""",
                    (clean["title"], clean["content"], clean["category"],
                     tags if clean["tags"] else row["tags"],
                     now + DRAFT_TTL_SECONDS, row["draft_id"]),
                )
                return _draft(conn, conn.execute(
                    "SELECT * FROM journal_drafts WHERE draft_id = ?",
                    (row["draft_id"],),
                ).fetchone())
        draft_id = conn.execute(
            """INSERT INTO journal_drafts (user_id, conversation_id, action, entry_id,
                   base_version, title, content, event_date, category, tags, expires_at,
                   anchor)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, conversation_id, action, entry_id, base_version, *values,
             now + DRAFT_TTL_SECONDS, anchor),
        ).lastrowid
        row = conn.execute(
            "SELECT * FROM journal_drafts WHERE draft_id = ?", (draft_id,)
        ).fetchone()
        return _draft(conn, row)

    return _write(work)


def drop_drafts_from(
    conn, user_id: int, conversation_id: int, anchor: int, keep: list[int] | None = None
) -> None:
    """Drop drafts of turns built on message `anchor` or later: history lost them."""
    kept = list(keep or [])
    marks = ",".join("?" for _ in kept)
    conn.execute(
        f"""DELETE FROM journal_drafts
             WHERE user_id = ? AND conversation_id = ? AND anchor >= ?
               {f'AND draft_id NOT IN ({marks})' if kept else ''}""",
        (user_id, conversation_id, anchor, *kept),
    )


def list_drafts(user_id: int, conversation_id: int) -> list[dict]:
    def work(conn):
        rows = conn.execute(
            _DRAFT + " AND conversation_id = ? ORDER BY draft_id",
            (user_id, int(time.time()), conversation_id),
        ).fetchall()
        return [_draft(conn, row) for row in rows]

    return _read(work)


def _pending(conn, user_id: int, draft_id: int):
    return conn.execute(
        _DRAFT + " AND draft_id = ?", (user_id, int(time.time()), draft_id)
    ).fetchone()


def _refuse_future(user_id: int, event_date: str) -> None:
    """The user's edits obey the same date rule as the model's drafts."""
    from backend.service.journal_dates import resolve_event_date

    today = datetime.now(ZoneInfo(db.get_user_timezone(user_id))).date()
    resolve_event_date(event_date, today)


def confirm_draft(user_id: int, draft_id: int, edits: dict | None = None) -> dict | None:
    """Apply a pending draft exactly once; None if there is no such draft."""
    if edits:
        _refuse_future(user_id, str(edits.get("event_date", "")))

    def work(conn):
        row = _pending(conn, user_id, draft_id)
        if row is None:
            return None
        action, entry_id = row["action"], row["entry_id"]
        fields = {**_draft(conn, row), **(edits or {} if action != "delete" else {})}
        if action != "create":
            entry = _get(conn, user_id, entry_id)
            if entry is None or entry_version(entry) != row["base_version"]:
                raise db.InvalidInput(
                    "This entry changed after the card was made. Ask again.")
            if action == "edit" and validate_fields(fields) == validate_fields(entry):
                raise db.InvalidInput("Nothing was changed. Edit the entry, then save.")
        if action == "create":
            entry_id = save_entry(conn, user_id, fields)
        elif action == "edit":
            update_in_transaction(
                conn, user_id, entry_id, {name: fields[name] for name in EDITABLE})
        shown = _get(conn, user_id, entry_id)
        if action == "delete":
            _delete(conn, user_id, entry_id)
        conn.execute("DELETE FROM journal_drafts WHERE draft_id = ?", (draft_id,))
        return {"action": action, "entry_id": entry_id, "title": shown["title"],
                "event_date": shown["event_date"]}

    return _write(work)


def dismiss_draft(user_id: int, draft_id: int) -> bool:
    def work(conn):
        row = _pending(conn, user_id, draft_id)
        if row is None:
            return False
        if row["action"] == "create":
            conn.execute(
                """UPDATE journal_drafts SET status = 'dismissed', content = '',
                       tags = '[]' WHERE draft_id = ?""",
                (draft_id,),
            )
        else:
            conn.execute("DELETE FROM journal_drafts WHERE draft_id = ?", (draft_id,))
        return True

    return _write(work)


def matching_ids(
    user_id: int,
    start: date | None,
    end: date | None,
    category: str = "",
    topic: str = "",
    query_vector: list[float] | None = None,
    model: str = "",
) -> list[int]:
    """Every matching entry id: best topic match first, else newest first.

    With a topic, entries that cannot be compared by meaning (no current
    embedding, or the topic could not be embedded) follow the ranked ones, so
    they are still read.
    """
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
    ranked, unindexed = [], []
    for row in rows:  # already newest first, which breaks ties
        similarity = similarities.get(row["id"])
        word = words.get(row["id"], 0)
        if not search_text.is_relevant(similarity, word):
            if similarity is None:
                unindexed.append(row["id"])
            continue
        meaning = (similarity + 1) / 2 if similarity is not None else 0
        ranked.append((0.7 * meaning + 0.3 * word, row["id"]))
    ranked.sort(key=lambda pair: -pair[0])
    return [entry_id for _, entry_id in ranked] + unindexed


# --------------------------------------------------------------------------- #
# The chat's latest question
# --------------------------------------------------------------------------- #
def save_question(user_id: int, conversation_id: int, state: dict) -> None:
    _write(lambda conn: conn.execute(
        """INSERT INTO journal_questions (conversation_id, user_id, state)
           VALUES (?, ?, ?)
           ON CONFLICT(conversation_id) DO UPDATE SET state = excluded.state
            WHERE user_id = excluded.user_id""",
        (conversation_id, user_id, json.dumps(state)),
    ))


def load_question(user_id: int, conversation_id: int) -> dict | None:
    row = _read(lambda conn: conn.execute(
        "SELECT state FROM journal_questions WHERE conversation_id = ? AND user_id = ?",
        (conversation_id, user_id),
    ).fetchone())
    return None if row is None else json.loads(row["state"])
