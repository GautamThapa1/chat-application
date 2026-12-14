"""Book proposals saved in records (books are behind RECORDS_BOOKS_ENABLED,
which only records reads: switched off, the save is refused)."""

from __future__ import annotations

from backend.chat import db
from backend.chat.records_client import client


def apply_proposal(user_id: int, conversation_id: int, proposal: dict,
                   edits: dict | None) -> dict:
    """Save a book proposal in records; its id is the retry key."""
    try:
        book = client().book_create(user_id, proposal["fields"],
                                    f"proposal:{proposal['proposal_id']}", conversation_id)
    except db.StaleVersion as exc:  # FAILED_PRECONDITION: books are turned off
        raise db.InvalidInput(str(exc)) from None
    return {"action": "create", "record_id": book["id"], **proposal["fields"]}


def card_before(user_id: int, proposal: dict) -> None:
    return None
