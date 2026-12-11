"""The trackers specialist's tools: draft a record, or correct one.

Nothing here saves a record: a draft waits for its card. Amounts must be
numbers the user wrote, a repeated message makes nothing new, and a
correction picks the obvious record or asks.
"""

import hashlib
import re
import time
from decimal import Decimal, InvalidOperation

from backend.llm import ports
from backend.llm.journal_dates import period_range, resolve_event_date
from backend.llm.journal_tools import today_for
from backend.llm.tracker_units import (
    ALIASES, normalize_unit, number_counts, numbers_in, to_x100,
)

MAX_DRAFTS_PER_REPLY = 5
REPEAT_WINDOW_SECONDS = 600
DRAFT_READY = "🔢 Record draft ready"
DELETE_READY = "🗑️ Delete card ready"
# Words that say nothing about what an amount was for.
_FILLER = frozenset("""
    i we my me our it its was is were be been just about around roughly total
    spent spend spending paid pay paying cost costs costing used today yesterday
    on for of in at and a an the this that some
""".split()) | {word for alias in ALIASES for word in alias.split()}
_WORD = re.compile(r"[a-z]+")

def _source_hash(message: str) -> str:
    return hashlib.sha256(" ".join(message.lower().split()).encode()).hexdigest()


def _amounts(items, message: str) -> list[dict]:
    """[{"amount", "unit"}] as said -> [{"unit", "amount_x100"}], or ports.InvalidInput."""
    if not isinstance(items, list) or not items:
        raise ports.InvalidInput("Give at least one amount with its unit.")
    said = numbers_in(message)
    clean = []
    for item in items:
        if not isinstance(item, dict):
            raise ports.InvalidInput("Each amount needs an amount and a unit.")
        try:
            value = Decimal(str(item.get("amount")))
        except (InvalidOperation, ValueError):
            raise ports.InvalidInput("Each amount must be a number.") from None
        if value not in said:
            raise ports.InvalidInput(
                f"Amount {item.get('amount')} is not in the user's message. "
                "Ask the user for it.")
        unit, factor = normalize_unit(str(item.get("unit") or ""))
        clean.append({"unit": unit, "amount_x100": to_x100(value * factor)})
    return clean


def _date(user_id: int, text) -> str:
    try:
        return resolve_event_date(str(text or ""), today_for(user_id)).isoformat()
    except ports.InvalidInput as exc:
        raise ports.InvalidInput(str(exc).replace("A journal date", "A record's date")) from None


def _merge(old: list[dict], new: list[dict]) -> list[dict]:
    """Replace the amounts in the units given; keep the others."""
    given = {a["unit"]: a for a in new}
    return [given.pop(a["unit"], a) for a in old] + list(given.values())


def _same(draft_or_record: dict, fields: dict) -> bool:
    return all(draft_or_record[name] == fields[name]
               for name in ("category", "event_date", "amounts"))


def _says_what_for(message: str) -> bool:
    """True if the message has a word beyond amounts, units and filler."""
    return any(word not in _FILLER for word in _WORD.findall(message.lower()))


def _repeat_of(found: list[dict], fields: dict, seen: set) -> dict | None:
    """The earlier item this proposal repeats: the same values, else the same
    category and note (a corrected draft). Each item is matched once per reply."""
    fresh = [item for item in found
             if (item["kind"], item.get("draft_id") or item.get("record_id")) not in seen]
    return (next((item for item in fresh if _same(item, fields)), None)
            or next((item for item in fresh if item["category"] == fields["category"]
                     and item["note"] == fields["note"]), None))


def _remember(control, draft: dict) -> dict:
    if draft["draft_id"] not in control.tracker_drafts:
        control.tracker_drafts.append(draft["draft_id"])
    return {**draft, "status": DRAFT_READY}


def _propose(user_id: int, args: dict, control, message: str) -> dict:
    if not _says_what_for(message):
        raise ports.InvalidInput(
            "The message does not say what it was for. Ask the user what it was for.")
    fields = ports.data().tracker_validate({
        "category": args.get("category"),
        "event_date": _date(user_id, args.get("date")),
        "note": args.get("note", ""),
        "amounts": _amounts(args.get("amounts"), message),
    })
    # Another specialist of this reply may draft the same record again (a split
    # hand-off). Identical records are kept apart only as often as the message
    # writes their amount ("300 and 300 on coffee").
    made = [d for d in ports.data().tracker_list_drafts(user_id, control.conversation_id)
            if d["draft_id"] in control.tracker_drafts and _same(d, fields)
            and d["note"] == fields["note"]]
    counts = number_counts(message)
    times_said = min(counts[Decimal(str(item["amount"]))] for item in args["amounts"])
    if made and len(made) >= times_said:
        return {**made[0], "status": "Already drafted"}
    source = _source_hash(message)
    since = int(time.time()) - REPEAT_WINDOW_SECONDS
    found = _repeat_of(
        ports.data().tracker_recent_drafts_and_records(user_id, control.conversation_id, source, since),
        fields, control.tracker_seen)
    if found is not None:
        if found["kind"] == "draft":
            control.tracker_seen.add(("draft", found["draft_id"]))
            return {**found, "status": "Already drafted"}
        control.tracker_seen.add(("record", found["record_id"]))
        return {**found, "status": "Already saved",
                "note_for_you": "This message was already saved. Make nothing new."}
    draft = ports.data().tracker_create_draft(
        user_id, control.conversation_id, "create", fields, source_hash=source,
        anchor=control.turn_anchor or 0)
    control.tracker_seen.add(("draft", draft["draft_id"]))
    return _remember(control, draft)


def _describe(item: dict) -> str:
    amounts = ", ".join(f"{a['amount_x100'] / 100:g} {a['unit']}" for a in item["amounts"])
    return f"{item['category']} {amounts} ({item['event_date']})"


def _correct(user_id: int, args: dict, control, message: str) -> dict:
    category = str(args.get("category") or "").strip().lower()
    pending = [d for d in ports.data().tracker_list_drafts(user_id, control.conversation_id)
               if not category or d["category"] == category]
    record = ports.data().tracker_newest_record_from(user_id, control.conversation_id)
    if record is not None and category and record["category"] != category:
        record = None
    # What was logged last: a record saved after every pending draft, else the
    # drafts of the newest message that made one.
    if pending and (record is None or max(d["created_at"] for d in pending)
                    >= record["created_at"]):
        newest = max(pending, key=lambda d: (d["created_at"], d["draft_id"]))
        pending = [d for d in pending if d["source_hash"] == newest["source_hash"]]
        if len(pending) > 1:
            return {"error": "Several records match: "
                    + "; ".join(_describe(d) for d in pending) + ". Ask which one."}
        target = pending[0]
    else:
        pending, target = [], record
    if target is None:
        return {"error": "No record from this chat to correct. Ask the user what to log."}
    fields = {
        "category": target["category"], "event_date": target["event_date"],
        "note": target["note"], "amounts": target["amounts"],
    }
    if "amounts" in args:
        fields["amounts"] = _merge(target["amounts"], _amounts(args["amounts"], message))
    if args.get("date"):
        fields["event_date"] = _date(user_id, args["date"])
    if "note" in args:
        fields["note"] = args["note"]
    fields = ports.data().tracker_validate(fields)
    if _same(target, fields) and fields["note"] == target["note"]:
        return {"error": "Nothing to change. Ask the user what to correct."}
    if pending:
        draft = ports.data().tracker_update_draft(user_id, target["draft_id"], fields)
    else:
        draft = ports.data().tracker_create_draft(
            user_id, control.conversation_id, "edit", fields,
            record_id=target["record_id"], source_hash=_source_hash(message),
            anchor=control.turn_anchor or 0)
    return _remember(control, draft)


def _list(user_id: int, args: dict) -> dict:
    category = str(args.get("category") or "").strip().lower()
    start, end = period_range(
        str(args.get("period") or ""), today_for(user_id),
        str(args.get("start") or ""), str(args.get("end") or ""))
    return {"records": ports.data().tracker_list_records(user_id, start, end, category)}


def _delete(user_id: int, args: dict, control) -> dict:
    draft = ports.data().tracker_create_draft(
        user_id, control.conversation_id, "delete", {}, record_id=args["record_id"],
        anchor=control.turn_anchor or 0)
    _remember(control, draft)
    return {**draft, "status": f"{DELETE_READY}: {_describe(draft)}",
            "note_for_you": "Nothing is deleted until the user presses Delete record "
                            "on the card. Say so in one short sentence."}


def run(name: str, args: dict, user_id: int, control, user_message: str) -> dict:
    try:
        if name == "list_tracker_records":
            return _list(user_id, args)
        if control is None or control.conversation_id is None:
            raise ports.InvalidInput("Records need a saved chat.")
        if len(control.tracker_drafts) >= MAX_DRAFTS_PER_REPLY:
            raise ports.InvalidInput(
                f"Only {MAX_DRAFTS_PER_REPLY} records can be drafted in one reply. "
                "Tell the user which were left out.")
        if name == "propose_tracker_record":
            return _propose(user_id, args, control, user_message)
        if name == "delete_tracker_record":
            return _delete(user_id, args, control)
        return _correct(user_id, args, control, user_message)
    except ports.InvalidInput as exc:
        return {"error": str(exc)}
