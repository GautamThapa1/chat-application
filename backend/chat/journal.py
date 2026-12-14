"""The journal in chat: validating fields, saving a proposal through the
records service (which holds the entries), and each chat's journal question
state (`journal_questions`, for "more" and follow-ups).
"""

import hashlib
import json
from datetime import date

from backend.chat import db
from backend.chat.records_client import RecordNotFound, client

CATEGORIES = ("work", "personal")
MAX_TAGS = 5
MAX_TAG_CHARS = 40
MAX_TITLE_CHARS = 200
MAX_CONTENT_CHARS = 10_000
EDITABLE = ("title", "content", "event_date", "category", "tags")
CHANGED = "This entry changed after the card was made. Ask again."


def create_tables(conn) -> None:
    """Chat's journal tables inside init_db()'s transaction: the per-chat
    question state. Entries live in records."""
    # Pending changes now wait in the agent's graph state (record proposals).
    conn.execute("DROP TABLE IF EXISTS journal_drafts")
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


def entry_version(entry: dict) -> str:
    """Changes whenever any editable field does."""
    text = json.dumps([entry[name] for name in EDITABLE], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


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


def get_entry(user_id: int, entry_id: int) -> dict | None:
    found = client().journal_get(user_id, [entry_id])
    return found[0] if found else None


def apply_proposal(user_id: int, conversation_id: int, proposal: dict,
                   edits: dict | None) -> dict:
    """Save a journal proposal in records; its id is the retry key."""
    action, entry_id = proposal["action"], proposal["record_id"]
    key = f"proposal:{proposal['proposal_id']}"
    fields = validate_fields(
        {**proposal["fields"], **((edits or {}) if action != "delete" else {})})
    if action == "create":
        entry = client().journal_create(user_id, fields, key, conversation_id)
        return {"action": action, "entry_id": entry["id"], "title": entry["title"],
                "event_date": entry["event_date"]}
    entry = get_entry(user_id, entry_id)
    if entry is None:
        raise db.InvalidInput(CHANGED)
    try:
        if action == "edit":
            if (entry["version"] == proposal["base_version"]
                    and fields == validate_fields(entry)):
                raise db.InvalidInput("Nothing was changed. Edit the entry, then save.")
            entry = client().journal_update(
                user_id, entry_id, fields, proposal["base_version"], key)
        else:
            client().journal_delete(user_id, entry_id, proposal["base_version"], key)
    except (db.StaleVersion, RecordNotFound):
        raise db.InvalidInput(CHANGED) from None
    return {"action": action, "entry_id": entry_id, "title": entry["title"],
            "event_date": entry["event_date"]}


def card_before(user_id: int, proposal: dict) -> dict | None:
    """An edit card's "Was" block: the entry as it is now."""
    if proposal["action"] != "edit":
        return None
    entry = get_entry(user_id, proposal["record_id"])
    return entry and {name: entry[name] for name in EDITABLE}


def clear_entries_idempotent(
    user_id: int, idempotency_key: str, *, confirmation: tuple[int, str | None] | None = None,
) -> dict:
    """Delete the user's whole journal (in records) and the saved journal
    questions, only with the user's "Delete all" on a card (clear_cards.confirm).

    The confirmation is used up in the same chat transaction that asks records
    to clear, keyed by the card, so a failure leaves the card and a retry
    clears once."""
    if confirmation is None or not idempotency_key:
        raise ValueError("Clearing the journal needs a confirmation and an idempotency key.")

    def work(conn) -> dict:
        card = db.confirmation_key(conn, user_id, "clear_journal", confirmation)
        db._consume_confirmation(conn, user_id, "clear_journal", confirmation)
        conn.execute("DELETE FROM journal_questions WHERE user_id = ?", (user_id,))
        return {"deleted_count": client().journal_clear(user_id, f"clear:{card}")}

    return _write(work)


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
