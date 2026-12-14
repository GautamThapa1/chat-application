"""Tracker records in chat: validating fields and saving a proposal through
the records service, which holds the records and sums the totals.
"""

import hashlib
import json
from datetime import date

from backend.chat import db
from backend.chat.records_client import RecordNotFound, client
from backend.llm.tracker_units import (
    CATEGORIES, MAX_AMOUNT, MAX_AMOUNTS, MAX_NOTE_CHARS, UNITS,
)

CHANGED = "This record changed after the card was made. Ask again."


def create_tables(conn) -> None:
    """Pending records now wait in the agent's graph state (record proposals);
    the records themselves live in records."""
    conn.execute("DROP TABLE IF EXISTS tracker_drafts")


def validate(fields: dict) -> dict:
    """The clean fields of a record, or db.InvalidInput."""
    category = str(fields.get("category") or "").strip().lower()
    if category not in CATEGORIES:
        raise db.InvalidInput(f"The category must be one of: {', '.join(CATEGORIES)}.")
    event_date = str(fields.get("event_date") or "")
    try:
        date.fromisoformat(event_date)
    except ValueError:
        raise db.InvalidInput("The date must be YYYY-MM-DD.") from None
    note = " ".join(str(fields.get("note") or "").split())
    if len(note) > MAX_NOTE_CHARS:
        raise db.InvalidInput(f"The note can have at most {MAX_NOTE_CHARS} characters.")
    amounts = fields.get("amounts")
    if not isinstance(amounts, list) or not 1 <= len(amounts) <= MAX_AMOUNTS:
        raise db.InvalidInput(f"A record needs 1 to {MAX_AMOUNTS} amounts.")
    clean = {}
    for item in amounts:
        unit = item.get("unit") if isinstance(item, dict) else None
        if unit not in UNITS:
            raise db.InvalidInput(f"Unit must be one of: {', '.join(UNITS)}.")
        if unit in clean:
            raise db.InvalidInput("Each amount in a record needs a different unit.")
        x100 = item.get("amount_x100")
        if type(x100) is not int or not 0 < x100 <= MAX_AMOUNT * 100:
            raise db.InvalidInput("An amount must be more than 0 and at most 1,000,000,000.")
        clean[unit] = x100
    return {
        "category": category, "event_date": event_date, "note": note,
        "amounts": [{"unit": unit, "amount_x100": clean[unit]} for unit in UNITS
                    if unit in clean],
    }


def _fields(item: dict) -> dict:
    return {name: item[name] for name in ("category", "event_date", "note", "amounts")}


def version_of(record: dict) -> str:
    """The opaque version records gives a record."""
    if record.get("version"):
        return record["version"]
    text = json.dumps(_fields(record), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def get_record(user_id: int, record_id: int) -> dict | None:
    return client().tracker_get(user_id, record_id)


def apply_proposal(user_id: int, conversation_id: int, proposal: dict,
                   edits: dict | None) -> dict:
    """Save a tracker proposal in records; its id is the retry key."""
    record_id, key = proposal["record_id"], f"proposal:{proposal['proposal_id']}"
    try:
        if proposal["action"] == "delete":
            client().tracker_delete(user_id, record_id, proposal["base_version"], key)
            return {"action": "delete", "record_id": record_id, **_fields(proposal["fields"])}
        clean = validate(edits or proposal["fields"])
        if proposal["action"] == "edit":
            client().tracker_update(user_id, record_id, clean, proposal["base_version"], key)
            return {"action": "edit", "record_id": record_id, **clean}
    except (db.StaleVersion, RecordNotFound):
        raise db.InvalidInput(CHANGED) from None
    record = client().tracker_create(user_id, clean, key, conversation_id,
                                     proposal.get("source_hash", ""))
    return {"action": "create", "record_id": record["record_id"], **clean}


def card_before(user_id: int, proposal: dict) -> dict | None:
    if proposal["action"] != "edit":
        return None
    record = get_record(user_id, proposal["record_id"])
    return record and _fields(record)


def clear_records_idempotent(
    user_id: int, idempotency_key: str, *, confirmation: tuple[int, str] | None = None,
) -> dict:
    """Delete all the user's records, or one category's, after the card's press.

    The category comes from the confirmation, never from the confirming call.
    The confirmation is used up in the chat transaction that asks records to
    clear, keyed by the card, so a failure leaves the card and a retry clears once.
    """
    if confirmation is None or not idempotency_key:
        raise ValueError("Clearing records needs a confirmation and an idempotency key.")
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            card = db.confirmation_key(conn, user_id, "clear_trackers", confirmation)
            category = db._consume_confirmation(conn, user_id, "clear_trackers", confirmation)
            return client().tracker_clear(user_id, category, f"clear:{card}")
    finally:
        conn.close()
