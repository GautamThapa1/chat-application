"""Test helpers: park record proposals in a chat and answer them, as cards do
(the web app's card answers, backend/orchestrator/proposals.py)."""

import asyncio
import uuid

from backend.llm import ports, proposals
from backend.orchestrator import proposals as answers
from backend.orchestrator import record_logic
from backend.orchestrator.grpc_session import Identity
from backend.orchestrator.records_client import client

GONE = ("This draft is no longer pending.", "This draft expired.")


def who(user_id: int, timezone: str = "UTC") -> Identity:
    return Identity(user_id=int(user_id), timezone=timezone)


def pending(user_id: int, conversation_id: int) -> list[dict]:
    return asyncio.run(answers.list_pending(who(user_id), conversation_id))


def park(user_id: int, conversation_id: int, proposal: dict) -> dict:
    """Add `proposal` to the chat's pending ones."""
    parked = asyncio.run(answers._parked(who(user_id), conversation_id))
    asyncio.run(answers.seed_pending(who(user_id), conversation_id, [*parked, proposal]))
    return proposal


def tracker(user_id: int, conversation_id: int, action: str, fields: dict | None = None,
            record_id: int | None = None) -> dict:
    """A pending tracker proposal; edit and delete take the record's version."""
    record = client().tracker_get(user_id, record_id) if record_id else None
    if action != "create" and record is None:
        raise ports.InvalidInput("That record was not found.")
    if action == "delete":
        fields = {name: record[name] for name in ("category", "event_date", "note", "amounts")}
    return park(user_id, conversation_id, proposals.new(
        "tracker", action, record_logic.validate_tracker(fields), record_id=record_id,
        base_version=record_logic.tracker_version(record) if record else ""))


def journal_entry(user_id: int, conversation_id: int, action: str, fields: dict,
                  entry: dict | None = None) -> dict:
    return park(user_id, conversation_id, proposals.new(
        "journal", action, record_logic.validate_journal(fields),
        record_id=entry and entry["id"],
        base_version=record_logic.entry_version(entry) if entry else ""))


def resolve(user_id: int, conversation_id: int, proposal_id: str, decision: str,
            edits: dict | None = None, request_id: str = "") -> dict:
    return asyncio.run(answers.resolve(who(user_id), conversation_id, proposal_id, decision,
                                       edits, request_id))


def save(user_id: int, conversation_id: int, proposal: dict, edits: dict | None = None):
    """The saved record, None if no longer pending; other refusals raise InvalidInput."""
    outcome = resolve(user_id, conversation_id, proposal["proposal_id"], "save", edits)
    if outcome["status"] == "refused":
        if outcome["message"] in GONE:
            return None
        raise ports.InvalidInput(outcome["message"])
    return outcome["record"]


def dismiss(user_id: int, conversation_id: int, proposal: dict) -> bool:
    return resolve(user_id, conversation_id, proposal["proposal_id"],
                   "dismiss")["status"] == "dismissed"


def apply(user_id: int, conversation_id: int, proposal: dict, edits: dict | None = None):
    return record_logic.apply(user_id, conversation_id, proposal, edits)


def saved_record(user_id: int, conversation_id: int, fields: dict) -> int:
    """A tracker record saved at once (setup for tests)."""
    return apply(user_id, conversation_id, proposals.new(
        "tracker", "create", record_logic.validate_tracker(fields)))["record_id"]


# ---- What records holds --------------------------------------------------------
def journal_entries(user_id: int) -> list[dict]:
    return client().journal_get(user_id, client().journal_search(user_id, None, None))


def add_journal_entry(user_id: int, fields: dict) -> int:
    """A journal entry saved at once (setup for tests); its id."""
    return client().journal_create(user_id, record_logic.validate_journal(fields),
                                   f"test:{uuid.uuid4().hex}")["id"]


def tracker_totals(user_id: int, start=None, end=None, category: str = "", unit: str = ""):
    return client().tracker_totals(user_id, start, end, category, unit)


def tracker_records(user_id: int) -> list[dict]:
    return client().tracker_list(user_id)[0]


def delete_journal_entry(user_id: int, entry_id: int) -> None:
    """Delete a journal entry at once (setup for tests)."""
    entry = client().journal_get(user_id, [entry_id])[0]
    client().journal_delete(user_id, entry_id, entry["version"], f"test:{uuid.uuid4().hex}")
