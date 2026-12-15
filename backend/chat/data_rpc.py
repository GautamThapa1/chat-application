"""CallData: the LLM library's data port (``ports.ChatData``), served over one RPC
to a turn that runs outside chat (plan 3).

Only the methods listed here can be called. The user is always the caller's
identity, passed first; an argument named ``user_id`` is refused, so the model's
arguments can never pick another user.
"""

from __future__ import annotations

import inspect
from datetime import date
from typing import Any

from backend.chat import db
from backend.chat.llm_data import ChatDataAdapter
from backend.chat.llm_records import RecordsAdapter
from backend.llm import ports

# Notes, memories and tasks live in records (plan 2b): the web app calls it.
METHODS = frozenset({
    "turn_seed", "reserve_web_search", "clear_card_request", "user_timezone",
    "journal_load_question", "journal_save_question",
})

# ports.RecordsPort, still answered through chat (which calls records) while
# llm_records needs chat's journal, trackers and record_proposals modules.
RECORD_METHODS = frozenset({
    "normalize", "journal_matching_ids", "journal_get_entries", "journal_get_entry",
    "books_enabled", "book_list", "tracker_get_record",
    "tracker_totals", "tracker_records_from_message", "tracker_newest_record_from",
    "tracker_list_records",
})
# RecordsPort methods that take no user.
PURE_RECORD_METHODS = frozenset({
    "journal_validate_fields", "journal_entry_version", "tracker_version",
})
_DATE_ARGS = ("start", "end")

_adapter = ChatDataAdapter()
_records = RecordsAdapter()


class UnknownCall(ValueError):
    """A method that is not served, or arguments it does not take."""


def call(user_id: int, method: str, args: Any) -> Any:
    """Run one allowed data method for ``user_id``; raises UnknownCall."""
    if not isinstance(args, dict) or "user_id" in args:
        raise UnknownCall("Invalid arguments.")
    args = dict(args)
    try:
        for name in _DATE_ARGS:
            if args.get(name) is not None:
                args[name] = date.fromisoformat(args[name])
    except (TypeError, ValueError) as exc:
        raise UnknownCall("Invalid arguments.") from exc
    if method in PURE_RECORD_METHODS:
        target, leading = getattr(_records, method), ()
    elif method in RECORD_METHODS:
        target, leading = getattr(_records, method), (user_id,)
    elif method in METHODS:
        target, leading = getattr(_adapter, method), (user_id,)
    else:
        raise UnknownCall("Unknown data method.")
    try:  # wrong argument names or count; a TypeError inside still fails loudly
        inspect.signature(target).bind(*leading, **args)
    except TypeError as exc:
        raise UnknownCall("Invalid arguments.") from exc
    return target(*leading, **args)


ERROR_KINDS = (
    (ports.IdempotencyConflict, "idempotency_conflict"),
    (ports.InvalidInput, "invalid_input"),
    (ports.RecordsUnavailable, "records_unavailable"),
    (db.StaleVersion, "stale_version"),
)
