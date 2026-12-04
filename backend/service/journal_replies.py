"""Typed "yes" and "no" answers to the one draft the last reply offered."""

import re
from datetime import date

from backend.service import db, journal
from backend.service.journal_dates import format_day
from backend.service.turn_control import journal_offer

_YES = {"yes", "yes please"}
_NO = {"no"}
_OFFER = re.compile(r'Journal draft #(\d+) is waiting: reply "yes" [^\n]*$')
_DONE = {
    "create": "📔 Saved to your journal",
    "edit": "📔 Journal entry updated",
    "delete": "🗑️ Journal entry deleted",
}


def typed_answer(
    user_id: int, conversation_id: int, message: str, history: list[dict[str, str]]
) -> str | None:
    """Act on a typed answer and return the reply; None leaves it to the model."""
    word = message.strip().rstrip(".!").strip().lower()
    if word not in _YES | _NO or not history or history[-1]["role"] != "assistant":
        return None
    match = _OFFER.search(history[-1]["content"])
    if match is None:
        return None
    draft_id = int(match[1])
    draft = next(
        (d for d in journal.list_drafts(user_id, conversation_id)
         if d["draft_id"] == draft_id), None)
    if draft is None or match[0] != journal_offer(draft_id, draft["action"]):
        return None
    if word in _NO:
        if not journal.dismiss_draft(user_id, draft_id):
            return None
        if draft["action"] == "create":
            return "Dismissed. Nothing was saved."
        return "Nothing was changed."
    try:
        done = journal.confirm_draft(user_id, draft_id)
    except db.InvalidInput as exc:
        return str(exc)
    if done is None:
        return None
    day = format_day(date.fromisoformat(done["event_date"]))
    return f"{_DONE[done['action']]}: {done['title']} ({day})"
