"""Typed "yes" and "no" answers to the one draft the last reply offered."""

from datetime import date

from backend.llm import ports
from backend.llm.journal_dates import format_day
from backend.llm.turn_control import journal_offer

_YES = {"yes", "yes please"}
_NO = {"no"}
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
    # The newest pending draft whose offer line ends the last reply.
    draft = next(
        (d for d in reversed(ports.data().journal_list_drafts(user_id, conversation_id))
         if history[-1]["content"].endswith(journal_offer(d["title"], d["action"]))),
        None)
    if draft is None:
        return None
    draft_id = draft["draft_id"]
    if word in _NO:
        if not ports.data().journal_dismiss_draft(user_id, draft_id):
            return None
        if draft["action"] == "create":
            return "Dismissed. Nothing was saved."
        return "Nothing was changed."
    try:
        done = ports.data().journal_confirm_draft(user_id, draft_id)
    except ports.InvalidInput as exc:
        return str(exc)
    if done is None:
        return None
    day = format_day(date.fromisoformat(done["event_date"]))
    return f"{_DONE[done['action']]}: {done['title']} ({day})"
