"""Test helpers: park record proposals in a chat and answer them, as cards do."""

import asyncio

from backend.chat import db, journal, record_proposals, trackers
from backend.llm import proposals

GONE = ("This draft is no longer pending.", "This draft expired.")


def pending(user_id: int, conversation_id: int) -> list[dict]:
    return asyncio.run(record_proposals.list_pending(user_id, conversation_id))


def park(user_id: int, conversation_id: int, proposal: dict) -> dict:
    """Add `proposal` to the chat's pending ones."""
    parked = asyncio.run(record_proposals._parked(user_id, conversation_id))
    asyncio.run(record_proposals.seed_pending(user_id, conversation_id, [*parked, proposal]))
    return proposal


def tracker(user_id: int, conversation_id: int, action: str, fields: dict | None = None,
            record_id: int | None = None) -> dict:
    """A pending tracker proposal; edit and delete take the record's version."""
    record = trackers.get_record(user_id, record_id) if record_id else None
    if action != "create" and record is None:
        raise db.InvalidInput("That record was not found.")
    if action == "delete":
        fields = {name: record[name] for name in ("category", "event_date", "note", "amounts")}
    return park(user_id, conversation_id, proposals.new(
        "tracker", action, trackers.validate(fields), record_id=record_id,
        base_version=trackers.version_of(record) if record else ""))


def journal_entry(user_id: int, conversation_id: int, action: str, fields: dict,
                  entry: dict | None = None) -> dict:
    return park(user_id, conversation_id, proposals.new(
        "journal", action, journal.validate_fields(fields),
        record_id=entry and entry["id"],
        base_version=journal.entry_version(entry) if entry else ""))


def save(user_id: int, conversation_id: int, proposal: dict, edits: dict | None = None):
    """The saved record, None if no longer pending; other refusals raise InvalidInput."""
    outcome = asyncio.run(record_proposals.resolve(
        user_id, conversation_id, proposal["proposal_id"], "save", edits))
    if outcome["status"] == "refused":
        if outcome["message"] in GONE:
            return None
        raise db.InvalidInput(outcome["message"])
    return outcome["record"]


def dismiss(user_id: int, conversation_id: int, proposal: dict) -> bool:
    return asyncio.run(record_proposals.resolve(
        user_id, conversation_id, proposal["proposal_id"], "dismiss", None)
    )["status"] == "dismissed"


def saved_record(user_id: int, conversation_id: int, fields: dict) -> int:
    """A tracker record saved at once (setup for tests)."""
    return record_proposals.apply(user_id, conversation_id, proposals.new(
        "tracker", "create", trackers.validate(fields)), None)["record_id"]


# ---- What records holds (through chat's records client) -----------------------
def journal_entries(user_id: int) -> list[dict]:
    from backend.chat.records_client import client

    return client().journal_get(user_id, client().journal_search(user_id, None, None))


def add_journal_entry(user_id: int, fields: dict) -> int:
    """A journal entry saved at once (setup for tests); its id."""
    import uuid

    from backend.chat.records_client import client

    return client().journal_create(user_id, journal.validate_fields(fields),
                                   f"test:{uuid.uuid4().hex}")["id"]


def tracker_totals(user_id: int, start=None, end=None, category: str = "", unit: str = ""):
    from backend.chat.records_client import client

    return client().tracker_totals(user_id, start, end, category, unit)


def tracker_records(user_id: int) -> list[dict]:
    from backend.chat.records_client import client

    return client().tracker_list(user_id)[0]


def delete_journal_entry(user_id: int, entry_id: int) -> None:
    """Delete a journal entry at once (setup for tests)."""
    import uuid

    from backend.chat.records_client import client

    entry = client().journal_get(user_id, [entry_id])[0]
    client().journal_delete(user_id, entry_id, entry["version"], f"test:{uuid.uuid4().hex}")
