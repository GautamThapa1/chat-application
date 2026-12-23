"""The trackers specialist's tools: draft a record, or correct one.

Nothing here saves a record: a draft waits for its card. Amounts must be
numbers the user wrote, a repeated message makes nothing new, and a
correction picks the obvious record or asks.
"""

import hashlib
import re
import time
from datetime import date
from decimal import Decimal

from backend.llm import ports, proposals
from backend.llm.journal_dates import format_day, period_range
from backend.llm.journal_tools import today_for
from backend.llm.tracker_units import ALIASES, format_amount, number_counts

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


def _normalize(user_id: int, action: str, fields: dict, message: str) -> dict:
    """Records' rules: amounts the user wrote, units, date words, categories."""
    return ports.records().normalize(user_id, "tracker", action, fields, message)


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


def _seen_key(item: dict) -> tuple:
    return (item["kind"], item.get("proposal_id") or item.get("record_id"))


def _repeat_of(found: list[dict], fields: dict, seen: set) -> dict | None:
    """The earlier item this proposal repeats: the same values, else the same
    category and note (a corrected draft). Each item is matched once per reply."""
    fresh = [item for item in found if _seen_key(item) not in seen]
    return (next((item for item in fresh if _same(item, fields)), None)
            or next((item for item in fresh if item["category"] == fields["category"]
                     and item["note"] == fields["note"]), None))


def _pending(control) -> list[dict]:
    """The chat's pending tracker proposals, flattened like records."""
    return [{"kind": "proposal", "proposal_id": p["proposal_id"], "action": p["action"],
             "record_id": p["record_id"], "source_hash": p.get("source_hash", ""),
             "created_at": p["created_at"], **p["fields"]}
            for p in control.proposals if p["type"] == "tracker"]


def _proposal(control, proposal_id: str) -> dict:
    return next(p for p in control.proposals if p["proposal_id"] == proposal_id)


def _remember(control, proposal: dict) -> dict:
    control.touch(proposal)
    return {"proposal_id": proposal["proposal_id"], "action": proposal["action"],
            "record_id": proposal["record_id"], **proposal["fields"],
            "status": DRAFT_READY}


def _new(control, action: str, fields: dict, record: dict | None = None,
         source: str = "") -> dict:
    return proposals.new(
        "tracker", action, fields, record_id=record and record["record_id"],
        base_version=record and ports.records().tracker_version(record) or "",
        summary=fields["category"], source_hash=source)


def _propose(user_id: int, args: dict, control, message: str) -> dict:
    if not _says_what_for(message):
        raise ports.InvalidInput(
            "The message does not say what it was for. Ask the user what it was for.")
    fields = _normalize(user_id, "create", {
        "category": args.get("category"), "date": str(args.get("date") or ""),
        "note": args.get("note", ""), "amounts": args.get("amounts"),
    }, message)
    # Another specialist of this reply may draft the same record again (a split
    # hand-off). Identical records are kept apart only as often as the message
    # writes their amount ("300 and 300 on coffee").
    made = [d for d in _pending(control)
            if d["proposal_id"] in control.touched and _same(d, fields)
            and d["note"] == fields["note"]]
    counts = number_counts(message)
    times_said = min(counts[Decimal(str(item["amount"]))] for item in args["amounts"])
    if made and len(made) >= times_said:
        return {**made[0], "status": "Already drafted"}
    source = _source_hash(message)
    since = int(time.time()) - REPEAT_WINDOW_SECONDS
    found = _repeat_of(
        [d for d in _pending(control) if d["source_hash"] == source]
        + [{"kind": "record", **record} for record in
           ports.records().tracker_records_from_message(
               user_id, control.conversation_id, source, since)],
        fields, control.tracker_seen)
    if found is not None:
        control.tracker_seen.add(_seen_key(found))
        if found["kind"] == "proposal":
            control.touch(_proposal(control, found["proposal_id"]))
            return {**found, "status": "Already drafted"}
        return {**found, "status": "Already saved",
                "note_for_you": "This message was already saved. Make nothing new."}
    proposal = _new(control, "create", fields, source=source)
    control.tracker_seen.add(("proposal", proposal["proposal_id"]))
    return _remember(control, proposal)


def _describe(item: dict) -> str:
    amounts = ", ".join(f"{a['amount_x100'] / 100:g} {a['unit']}" for a in item["amounts"])
    return f"{item['category']} {amounts} ({item['event_date']})"


def _saved_with(user_id: int, control, record: dict) -> list[dict]:
    """The saved records made from the same message as `record`, it first."""
    if not record.get("source_hash"):
        return [record]
    same = ports.records().tracker_records_from_message(
        user_id, control.conversation_id, record["source_hash"], 0)
    return [record] + [r for r in same if r["record_id"] != record["record_id"]]


def _correct(user_id: int, args: dict, control, message: str) -> dict:
    category = str(args.get("category") or "").strip().lower()
    match = str(args.get("match") or "").strip().lower()
    everyone = args.get("all_from_message") is True
    if everyone and "amounts" in args:
        return {"error": "Amounts cannot change for several records at once. "
                         "Correct one record by naming it."}
    pending = [d for d in _pending(control)
               if d["action"] != "delete" and (not category or d["category"] == category)]
    record = ports.records().tracker_newest_record_from(user_id, control.conversation_id)
    if record is not None and category and record["category"] != category:
        record = None
    # What was logged last: a record saved after every pending proposal, else
    # the proposals of the newest message that made one.
    from_pending = bool(pending) and (
        record is None or max(d["created_at"] for d in pending) >= record["created_at"])
    if from_pending:
        newest = max(reversed(pending), key=lambda d: d["created_at"])
        group = [d for d in pending if d["source_hash"] == newest["source_hash"]]
    else:
        group = _saved_with(user_id, control, record) if record else []
        if category:
            group = [r for r in group if r["category"] == category]
    if not group:
        return {"error": "No record from this chat to correct. Ask the user what to log."}
    if everyone:
        targets = group
    elif match:
        targets = [t for t in group if match in t["note"].lower()]
        if not targets:
            return {"error": f"No record matched \"{match}\". "
                             "Ask the user which record they mean."}
    elif from_pending:
        targets = group
    else:
        targets = group[:1]  # the newest saved record, as before
    if len(targets) > 1 and not everyone:
        return {"error": "Several records match: "
                + "; ".join(_describe(d) for d in targets) + ". Ask which one."}
    made, refused = [], []
    for target in targets:
        try:
            made.append(_correct_one(user_id, control, target, from_pending, args, message))
        except ports.InvalidInput as exc:
            refused.append(str(exc))
    if not made:
        raise ports.InvalidInput(refused[0])
    return made[0] if len(made) == 1 and not everyone else {
        "status": DRAFT_READY, "drafts": made}


def _what_changed(before: dict, after: dict) -> list[str]:
    """One line per record that says what a correction changed, for the model
    to repeat: it cannot see the card, so without this it can only say "updated"."""
    name = f"{after['note'] or after['category']} ({after['category']})"
    parts = []
    if before["category"] != after["category"]:
        parts.append(f"category {before['category']} → {after['category']}")
    if before["event_date"] != after["event_date"]:
        parts.append("day " + " → ".join(
            format_day(date.fromisoformat(d)) for d in (before["event_date"], after["event_date"])))
    if before["note"] != after["note"]:
        parts.append(f"note \"{before['note']}\" → \"{after['note']}\"")
    shown = lambda item: ", ".join(format_amount(a["amount_x100"], a["unit"])  # noqa: E731
                                   for a in item["amounts"])
    if shown(before) != shown(after):
        parts.append(f"amount {shown(before)} → {shown(after)}")
    return [f"{name}: {'; '.join(parts)}"] if parts else []


def _correct_one(user_id: int, control, target: dict, pending: bool, args: dict,
                 message: str) -> dict:
    """The correction of one record: its pending proposal updated, or an edit
    proposal made for a saved record."""
    fields = {
        "category": target["category"], "event_date": target["event_date"],
        "note": target["note"], "amounts": target["amounts"],
    }
    if "amounts" in args:
        said = _normalize(user_id, "edit", {**fields, "amounts": args["amounts"]}, message)
        fields["amounts"] = _merge(target["amounts"], said["amounts"])
    if args.get("date"):
        fields["date"] = str(args["date"])
    if "note" in args:
        fields["note"] = args["note"]
    fields = _normalize(user_id, "edit", fields, message)
    if _same(target, fields) and fields["note"] == target["note"]:
        raise ports.InvalidInput("Nothing to change. Ask the user what to correct.")
    changes = _what_changed(target, fields)
    if pending:
        proposal = _proposal(control, target["proposal_id"])
        proposal["fields"] = fields
        return {**_remember(control, proposal), "changes": changes}
    drafted = _remember(control, _new(control, "edit", fields, target, _source_hash(message)))
    return {**drafted, "changes": changes}


def _list(user_id: int, args: dict) -> dict:
    category = str(args.get("category") or "").strip().lower()
    start, end = period_range(
        str(args.get("period") or ""), today_for(user_id),
        str(args.get("start") or ""), str(args.get("end") or ""))
    return {"records": ports.records().tracker_list_records(user_id, start, end, category)}


def _delete(user_id: int, args: dict, control) -> dict:
    record = ports.records().tracker_get_record(user_id, args["record_id"])
    if record is None:
        raise ports.InvalidInput("That record was not found.")
    fields = {name: record[name] for name in ("category", "event_date", "note", "amounts")}
    draft = _remember(control, _new(control, "delete", fields, record))
    return {**draft, "status": f"{DELETE_READY}: {_describe(draft)}",
            "note_for_you": "Nothing is deleted until the user presses Delete record "
                            "on the card. Say so in one short sentence."}


# The questions the trackers prompt tells the model to ask ("Which day was it?",
# "What was the 100 for?", "How much was it?"). An answer to one joins the
# messages before it, so a record can be built from several short answers.
_ASKED = re.compile(r"\bwhich day\b|\bwhat was the .{1,40}? for\b"
                    r"|\bhow much was (?:it|the [^?]{1,40})\?",
                    re.IGNORECASE)
_NUMBER_NOT_A_DATE = re.compile(r"(?<![\d-])\d+(?![\d]*-\d)")
MAX_JOINED = 4


def _with_earlier_answers(message: str, history: list[dict] | None) -> str:
    """The message a record is read from. If the reply before it was one of
    the trackers' questions, the user messages that led to it (up to four,
    stopping at any other reply) are joined in front, oldest first. A message
    with an amount of its own ("100 npr on tape") stands alone."""
    if not message.strip() or _NUMBER_NOT_A_DATE.search(message):
        return message
    earlier, end = [], len(history or [])
    while (end >= 2 and len(earlier) < MAX_JOINED
           and history[end - 1].get("role") == "assistant"
           and _ASKED.search(history[end - 1].get("content", ""))
           and history[end - 2].get("role") == "user"):
        earlier.insert(0, history[end - 2]["content"])
        end -= 2
    return " ".join([*earlier, message])


_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
# Numbers that say when, not how much. A bare 2000 may be money, so a year
# counts only after a word such as "in".
_WHEN = re.compile(
    rf"\b\d{{1,2}}(?::\d\d)?\s*[ap]\.?m\b|\b\d{{1,2}}:\d\d\b"
    rf"|\b{_DAY}\s+(?:of\s+)?{_MONTH}\b(?:,?\s+(?:19|20)\d\d\b)?"
    # Not "march 10 km".
    rf"|\b{_MONTH}\s+{_DAY}\b(?!\s*(?:km|kms|k|m|met(?:er|re)s?|miles?|min(?:ute)?s?|h|hrs?"
    r"|hours?|pages?|times)\b)(?:,?\s+(?:19|20)\d\d\b)?"
    r"|\bthe\s+\d{1,2}(?:st|nd|rd|th)\b"
    r"|\b(?:in|since|during)\s+(?:19|20)\d\d\b", re.IGNORECASE)


def has_amount(message: str, history: list[dict] | None) -> bool:
    """Whether the trackers could log something from this message, read with
    the answers before it: it has a number that is not a date or a time."""
    joined = _with_earlier_answers(message, history)
    return bool(_NUMBER_NOT_A_DATE.search(_WHEN.sub(" ", joined)))


def run(name: str, args: dict, user_id: int, control, user_message: str,
        history: list[dict] | None = None) -> dict:
    try:
        if name == "list_tracker_records":
            return _list(user_id, args)
        if control is None or control.conversation_id is None:
            raise ports.InvalidInput("Records need a saved chat.")
        if len(control.touched_proposals("tracker")) >= MAX_DRAFTS_PER_REPLY:
            raise ports.InvalidInput(
                f"Only {MAX_DRAFTS_PER_REPLY} records can be drafted in one reply. "
                "Tell the user which were left out.")
        if name == "propose_tracker_record":
            message = _with_earlier_answers(user_message, history)
            return _propose(user_id, args, control, message)
        if name == "delete_tracker_record":
            return _delete(user_id, args, control)
        return _correct(user_id, args, control, user_message)
    except ports.InvalidInput as exc:
        if control is not None:
            control.tracker_errors.append(str(exc))
        return {"error": str(exc)}
