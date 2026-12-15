"""CallData: the LLM library's data port (``ports.ChatData``), served over one RPC
to a turn that runs outside chat (plan 3).

Only the methods listed here can be called. The user is always the caller's
identity, passed first; an argument named ``user_id`` is refused, so the model's
arguments can never pick another user. A create keyed on the turn arrives as one
``turn_create`` call, since its ``execute`` callable cannot cross the wire.
"""

from __future__ import annotations

import inspect
from datetime import date
from typing import Any

from backend.chat import db
from backend.chat.llm_data import ChatDataAdapter
from backend.chat.llm_records import RecordsAdapter
from backend.llm import ports

METHODS = frozenset({
    "save_note_idempotent", "update_note_idempotent", "search_notes", "search_notes_hybrid",
    "note_title",
    "save_memory_idempotent", "update_memory_idempotent", "search_memories",
    "search_memories_hybrid", "list_memories", "memory_title",
    "create_task_idempotent", "update_task_deadline_idempotent", "complete_task_idempotent",
    "get_tasks", "task_title", "open_task_title",
    "turn_seed", "reserve_web_search", "clear_card_request", "user_timezone",
    "journal_load_question", "journal_save_question",
    "turn_create",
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


def _turn_create(user_id: int, kind: str, title: str, key: str, claimed: list,
                 content: str = "", due_at_local: str = "") -> dict:
    if kind == "task":
        request = _adapter.create_task_request(user_id, title, due_at_local)
    elif kind == "note":
        request = _adapter.note_save_request(user_id, title, content)
    elif kind == "memory":
        request = _adapter.memory_save_request(user_id, title, content)
    else:
        raise UnknownCall("Unknown create kind.")
    try:
        seen = {(str(operation), int(item_id)) for operation, item_id in claimed}
    except (TypeError, ValueError) as exc:
        raise UnknownCall("Invalid arguments.") from exc
    outcome, item, used = _adapter.run_turn_create(user_id, key, *request, seen)
    return {"outcome": outcome, "item": item, "used": used,
            "claimed": sorted([list(pair) for pair in seen], key=repr)}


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
    elif method == "turn_create":
        target, leading = _turn_create, (user_id,)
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
