"""Journal, tracker and book cards in the web app (plan 2b, moved from chat's
journal.py, trackers.py and books.py): field checks, versions, the "Was" block
and saving a proposal in records, once per proposal id (its retry key).

Errors the card shows are ports.InvalidInput; records being down is
ports.RecordsUnavailable.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date

from backend.llm import ports
from backend.llm.tracker_units import CATEGORIES, MAX_AMOUNT, MAX_AMOUNTS, MAX_NOTE_CHARS, UNITS
from backend.orchestrator.records_client import RecordNotFound, StaleVersion, client

InvalidInput = ports.InvalidInput

# ---- Journal -------------------------------------------------------------
JOURNAL_CATEGORIES = ("work", "personal")
MAX_TAGS = 5
MAX_TAG_CHARS = 40
MAX_TITLE_CHARS = 200
MAX_CONTENT_CHARS = 10_000
EDITABLE = ("title", "content", "event_date", "category", "tags")
ENTRY_CHANGED = "This entry changed after the card was made. Ask again."
RECORD_CHANGED = "This record changed after the card was made. Ask again."


def validate_journal(raw: dict) -> dict:
    """The five editable fields, cleaned; raises InvalidInput."""
    cleaned = {}
    for name, limit in (("title", MAX_TITLE_CHARS), ("content", MAX_CONTENT_CHARS)):
        value = raw.get(name)
        if not isinstance(value, str) or not value.strip():
            raise InvalidInput(f"The {name} must not be empty.")
        if len(value.strip()) > limit:
            raise InvalidInput(f"The {name} must be at most {limit} characters.")
        cleaned[name] = value.strip()
    try:
        cleaned["event_date"] = date.fromisoformat(str(raw.get("event_date"))).isoformat()
    except ValueError:
        raise InvalidInput("The date must look like 2026-12-04.") from None
    if raw.get("category") not in JOURNAL_CATEGORIES:
        raise InvalidInput("The category must be work or personal.")
    cleaned["category"] = raw["category"]
    tags = raw.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise InvalidInput("Tags must be a list of words.")
    names = (tag.strip().lower()[:MAX_TAG_CHARS] for tag in tags)
    cleaned["tags"] = list(dict.fromkeys(name for name in names if name))[:MAX_TAGS]
    return cleaned


def entry_version(entry: dict) -> str:
    """Changes whenever any editable field does."""
    text = json.dumps([entry[name] for name in EDITABLE], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def get_entry(user_id: int, entry_id: int) -> dict | None:
    found = client().journal_get(user_id, [entry_id])
    return found[0] if found else None


def _apply_journal(user_id: int, conversation_id: int, proposal: dict,
                   edits: dict | None) -> dict:
    action, entry_id = proposal["action"], proposal["record_id"]
    key = f"proposal:{proposal['proposal_id']}"
    fields = validate_journal(
        {**proposal["fields"], **((edits or {}) if action != "delete" else {})})
    if action == "create":
        entry = client().journal_create(user_id, fields, key, conversation_id,
                                        proposal.get("source_hash", ""))
        return {"action": action, "entry_id": entry["id"], "title": entry["title"],
                "event_date": entry["event_date"]}
    entry = get_entry(user_id, entry_id)
    if entry is None:
        raise InvalidInput(ENTRY_CHANGED)
    try:
        if action == "edit":
            if (entry["version"] == proposal["base_version"]
                    and fields == validate_journal(entry)):
                raise InvalidInput("Nothing was changed. Edit the entry, then save.")
            entry = client().journal_update(
                user_id, entry_id, fields, proposal["base_version"], key)
        else:
            client().journal_delete(user_id, entry_id, proposal["base_version"], key)
    except (StaleVersion, RecordNotFound):
        raise InvalidInput(ENTRY_CHANGED) from None
    return {"action": action, "entry_id": entry_id, "title": entry["title"],
            "event_date": entry["event_date"]}


def _journal_before(user_id: int, proposal: dict) -> dict | None:
    if proposal["action"] != "edit":
        return None
    entry = get_entry(user_id, proposal["record_id"])
    return entry and {name: entry[name] for name in EDITABLE}


# ---- Trackers ------------------------------------------------------------
def validate_tracker(fields: dict) -> dict:
    """The clean fields of a record, or InvalidInput."""
    category = str(fields.get("category") or "").strip().lower()
    if category not in CATEGORIES:
        raise InvalidInput(f"The category must be one of: {', '.join(CATEGORIES)}.")
    event_date = str(fields.get("event_date") or "")
    try:
        date.fromisoformat(event_date)
    except ValueError:
        raise InvalidInput("The date must be YYYY-MM-DD.") from None
    note = " ".join(str(fields.get("note") or "").split())
    if len(note) > MAX_NOTE_CHARS:
        raise InvalidInput(f"The note can have at most {MAX_NOTE_CHARS} characters.")
    amounts = fields.get("amounts")
    if not isinstance(amounts, list) or not 1 <= len(amounts) <= MAX_AMOUNTS:
        raise InvalidInput(f"A record needs 1 to {MAX_AMOUNTS} amounts.")
    clean = {}
    for item in amounts:
        unit = item.get("unit") if isinstance(item, dict) else None
        if unit not in UNITS:
            raise InvalidInput(f"Unit must be one of: {', '.join(UNITS)}.")
        if unit in clean:
            raise InvalidInput("Each amount in a record needs a different unit.")
        x100 = item.get("amount_x100")
        if type(x100) is not int or not 0 < x100 <= MAX_AMOUNT * 100:
            raise InvalidInput("An amount must be more than 0 and at most 1,000,000,000.")
        clean[unit] = x100
    return {
        "category": category, "event_date": event_date, "note": note,
        "amounts": [{"unit": unit, "amount_x100": clean[unit]} for unit in UNITS
                    if unit in clean],
    }


def _tracker_fields(item: dict) -> dict:
    return {name: item[name] for name in ("category", "event_date", "note", "amounts")}


def tracker_version(record: dict) -> str:
    """The opaque version records gives a record."""
    if record.get("version"):
        return record["version"]
    text = json.dumps(_tracker_fields(record), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _apply_tracker(user_id: int, conversation_id: int, proposal: dict,
                   edits: dict | None) -> dict:
    record_id, key = proposal["record_id"], f"proposal:{proposal['proposal_id']}"
    try:
        if proposal["action"] == "delete":
            client().tracker_delete(user_id, record_id, proposal["base_version"], key)
            return {"action": "delete", "record_id": record_id,
                    **_tracker_fields(proposal["fields"])}
        clean = validate_tracker(edits or proposal["fields"])
        if proposal["action"] == "edit":
            client().tracker_update(user_id, record_id, clean, proposal["base_version"], key)
            return {"action": "edit", "record_id": record_id, **clean}
    except (StaleVersion, RecordNotFound):
        raise InvalidInput(RECORD_CHANGED) from None
    record = client().tracker_create(user_id, clean, key, conversation_id,
                                     proposal.get("source_hash", ""))
    return {"action": "create", "record_id": record["record_id"], **clean}


def _tracker_before(user_id: int, proposal: dict) -> dict | None:
    if proposal["action"] != "edit":
        return None
    record = client().tracker_get(user_id, proposal["record_id"])
    return record and _tracker_fields(record)


# ---- Books ---------------------------------------------------------------
BOOKS_OFF = "Books are turned off."
_BOOK_FIELDS = ("title", "author", "finished_on", "rating")


def _apply_book(user_id: int, conversation_id: int, proposal: dict,
                edits: dict | None) -> dict:
    record_id, key = proposal["record_id"], f"proposal:{proposal['proposal_id']}"
    try:
        if proposal["action"] == "delete":
            client().book_delete(user_id, record_id, proposal["base_version"], key)
            return {"action": "delete", "record_id": record_id, **proposal["fields"]}
        # The card's edits go through records' rules (CreateBook takes only
        # normalised fields); Normalize refuses a future date or a bad rating.
        fields = (client().normalize(user_id, "book", "create", edits, "") if edits
                  else proposal["fields"])
        if proposal["action"] == "edit":
            book = client().book_update(user_id, record_id, fields,
                                        proposal["base_version"], key)
        else:
            book = client().book_create(user_id, fields, key, conversation_id,
                                        proposal.get("source_hash", ""))
    except StaleVersion as exc:  # FAILED_PRECONDITION: changed since, or books off
        raise InvalidInput(BOOKS_OFF if str(exc) == BOOKS_OFF else RECORD_CHANGED) from None
    except RecordNotFound:
        raise InvalidInput(RECORD_CHANGED) from None
    # Report what records saved: a retried key answers with the first Save's
    # fields, which may differ from this request's edits.
    return {"action": proposal["action"], "record_id": book["id"],
            **{name: book[name] for name in _BOOK_FIELDS}}


def _book_before(user_id: int, proposal: dict) -> dict | None:
    if proposal["action"] != "edit":
        return None
    try:
        book = client().book_get(user_id, proposal["record_id"])
    except StaleVersion:  # books are off: the card still lists, its Apply says so
        return None
    return book and {name: book[name] for name in _BOOK_FIELDS}


# ---- Any proposal --------------------------------------------------------
def apply(user_id: int, conversation_id: int, proposal: dict, edits: dict | None) -> dict:
    """Save one proposal in records exactly once (its id is the retry key)."""
    if proposal["type"] == "journal":
        return _apply_journal(user_id, conversation_id, proposal, edits)
    if proposal["type"] == "book":
        return _apply_book(user_id, conversation_id, proposal, edits)
    return _apply_tracker(user_id, conversation_id, proposal, edits)


def card_before(user_id: int, proposal: dict) -> dict | None:
    """An edit card's "Was" block: the record as it is now."""
    if proposal["type"] == "journal":
        return _journal_before(user_id, proposal)
    if proposal["type"] == "book":
        return _book_before(user_id, proposal)
    return _tracker_before(user_id, proposal)
