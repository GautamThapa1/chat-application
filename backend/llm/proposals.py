"""Record proposals: a journal or tracker change waiting for the user's Save.

A proposal lives in the graph state (parked at ``confirm_records``), never in
a table. Shape: {proposal_id, type, action, record_id, base_version, fields,
summary, created_at}, plus tool-only extras (source_hash, opened).
"""

import hashlib
import time
import uuid

TTL_SECONDS = 24 * 3600


def new(kind: str, action: str, fields: dict, *, record_id: int | None = None,
        base_version: str = "", summary: str = "", **extra) -> dict:
    return {
        "proposal_id": uuid.uuid4().hex, "type": kind, "action": action,
        "record_id": record_id, "base_version": base_version, "fields": dict(fields),
        "summary": summary, "created_at": int(time.time()), **extra,
    }


def expired(proposal: dict, now: float | None = None) -> bool:
    return (now if now is not None else time.time()) >= proposal["created_at"] + TTL_SECONDS


def event_key(event_date: str, title: str) -> str:
    """A dismissed journal event, without its text."""
    return hashlib.sha256(f"{event_date}\n{title.casefold()}".encode()).hexdigest()
