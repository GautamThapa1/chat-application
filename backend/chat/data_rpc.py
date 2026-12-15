"""CallData: the LLM library's data port (``ports.ChatData``), served over one RPC
to a turn that runs outside chat (plan 3).

Only the methods listed here can be called. The user is always the caller's
identity, passed first; an argument named ``user_id`` is refused, so the model's
arguments can never pick another user. A create keyed on the turn arrives as one
``turn_create`` call, since its ``execute`` callable cannot cross the wire.
"""

from __future__ import annotations

from typing import Any

from backend.chat import db
from backend.chat.llm_data import ChatDataAdapter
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

_adapter = ChatDataAdapter()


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
    seen = {(operation, item_id) for operation, item_id in claimed}
    outcome, item, used = _adapter.run_turn_create(user_id, key, *request, seen)
    return {"outcome": outcome, "item": item, "used": used,
            "claimed": sorted([list(pair) for pair in seen], key=repr)}


def call(user_id: int, method: str, args: Any) -> Any:
    """Run one allowed data method for ``user_id``; raises UnknownCall."""
    if method not in METHODS:
        raise UnknownCall("Unknown data method.")
    if not isinstance(args, dict) or "user_id" in args:
        raise UnknownCall("Invalid arguments.")
    target = _turn_create if method == "turn_create" else getattr(_adapter, method)
    try:
        return target(user_id, **args)
    except TypeError as exc:  # wrong argument names or count
        raise UnknownCall("Invalid arguments.") from exc


ERROR_KINDS = (
    (ports.IdempotencyConflict, "idempotency_conflict"),
    (ports.InvalidInput, "invalid_input"),
    (ports.RecordsUnavailable, "records_unavailable"),
    (db.StaleVersion, "stale_version"),
)
