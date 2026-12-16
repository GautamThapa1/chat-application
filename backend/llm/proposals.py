"""Record proposals: a journal or tracker change waiting for the user's Save.

A proposal lives in the graph state (parked at ``confirm_records``), never in
a table. Shape: {proposal_id, type, action, record_id, base_version, fields,
summary, created_at}, plus tool-only extras (source_hash, opened).
"""

import hashlib
import json
import time
import uuid

from backend.llm import ports

TTL_SECONDS = 24 * 3600


def new(kind: str, action: str, fields: dict, *, record_id: int | None = None,
        base_version: str = "", summary: str = "", **extra) -> dict:
    return {
        "proposal_id": uuid.uuid4().hex, "type": kind, "action": action,
        "record_id": record_id, "base_version": base_version, "fields": dict(fields),
        "summary": summary, "created_at": int(time.time()), **extra,
    }


def message_source(control, message: str) -> str:
    """The message a turn answers, as a hash: the same for its Regenerate (which
    shares the turn's anchor and seed, like create keys, and the text), and
    different for any other message, an edit of it included (an edit keeps the
    seed but not the words). Empty without a saved chat or anchor."""
    anchor = (control.create_anchor if control.create_anchor is not None
              else control.turn_anchor)
    if control.conversation_id is None or anchor is None:
        return ""
    words = " ".join(message.casefold().split())
    turn = json.dumps([control.conversation_id, anchor, control.create_seed, words])
    return hashlib.sha256(turn.encode("utf-8", "surrogatepass")).hexdigest()


def saved_from_this_message(user_id: int, kind: str, control, message: str) -> bool:
    """While regenerating: a journal entry or book this message saved is still
    there, so the rerun offers no copy of it, however it is worded now."""
    source = message_source(control, message)
    return bool(source) and not control.allow_writes and bool(
        ports.records().saved_from_message(user_id, kind, control.conversation_id, source))


def expired(proposal: dict, now: float | None = None) -> bool:
    return (now if now is not None else time.time()) >= proposal["created_at"] + TTL_SECONDS


def event_key(event_date: str, title: str) -> str:
    """A dismissed journal event, without its text."""
    return hashlib.sha256(f"{event_date}\n{title.casefold()}".encode()).hexdigest()
