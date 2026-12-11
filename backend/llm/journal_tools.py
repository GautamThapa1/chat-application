"""The journal tools. They only read, or leave a draft for the user to confirm."""

import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

from backend.llm.embeddings import QUERY_TASK_TYPE, embed_text, embedding_model
from backend.llm import ports
from backend.llm.journal_dates import period_range, resolve_event_date

logger = logging.getLogger(__name__)

PAGE_SIZE = 50
MORE_OFFER = 'Reply "more" for the next page.'
MAX_DRAFTS_PER_REPLY = 5
MAX_ITEM_CHARS = 2000
_NOT_FOUND = {"error": "Journal entry not found."}


def today_for(user_id: int) -> date:
    return datetime.now(ZoneInfo(ports.data().user_timezone(user_id))).date()


def embed_topic(gemini_client, topic: str) -> tuple[list[float] | None, str]:
    """The topic's vector and model; (None, model) to fall back to words."""
    model = embedding_model()
    if not topic or gemini_client is None:
        return None, model
    try:
        return embed_text(gemini_client, topic, task_type=QUERY_TASK_TYPE, model=model), model
    except Exception:
        logger.warning(
            "Journal topic embedding failed; using words.", exc_info=True)
        return None, model


def shortened(text: str) -> str:
    return text if len(text) <= MAX_ITEM_CHARS else text[:MAX_ITEM_CHARS] + "…"


def _text(args: dict, name: str) -> str:
    value = args.get(name, "")
    if not isinstance(value, str):
        raise ports.InvalidInput(f"The {name} must be text.")
    return value.strip()


def _list(user_id: int, args: dict, gemini_client) -> dict:
    page = args.get("page", 1)
    if isinstance(page, float) and page.is_integer():
        page = int(page)
    if not isinstance(page, int) or page < 1:
        raise ports.InvalidInput("The page must be 1 or more.")
    start, end = period_range(
        _text(args, "period"), today_for(user_id), _text(args, "start"), _text(args, "end"))
    topic = _text(args, "topic")
    vector, model = embed_topic(gemini_client, topic)
    ids = ports.data().journal_matching_ids(
        user_id, start, end, _text(args, "category"), topic, vector, model)
    pages = max(1, -(-len(ids) // PAGE_SIZE))
    if page > pages:
        raise ports.InvalidInput(f"There are only {pages} pages.")
    chosen = ports.data().journal_get_entries(user_id, ids[(page - 1) * PAGE_SIZE:page * PAGE_SIZE])
    return {
        "entries": [{**entry, "content": shortened(entry["content"])} for entry in chosen],
        "page": page, "pages": pages, "total": len(ids),
    }


def _draft(user_id: int, name: str, args: dict, control) -> dict:
    if control is None or control.conversation_id is None:
        raise ports.InvalidInput("Journal changes need a saved chat.")
    if len(control.journal_drafts) >= MAX_DRAFTS_PER_REPLY:
        raise ports.InvalidInput(
            f"Only {MAX_DRAFTS_PER_REPLY} journal drafts can be made in one reply. "
            "Tell the user which were left out.")
    changes = {key: args[key] for key in ("title", "content", "category", "tags")
               if key in args}
    entry, entry_id, version, opened = None, None, "", False
    if name != "propose_journal_entry":
        entry_id = args.get("entry_id")
        if isinstance(entry_id, float) and entry_id.is_integer():
            entry_id = int(entry_id)
        if not isinstance(entry_id, int) or not 1 <= entry_id < 2**63:
            raise ports.InvalidInput("The entry_id must be a positive integer.")
        entry = ports.data().journal_get_entry(user_id, entry_id)
        if entry is None:
            return dict(_NOT_FOUND)
        version = ports.data().journal_entry_version(entry)
    if name == "delete_journal_entry":
        action, fields = "delete", entry
    else:
        action = "create" if entry is None else "edit"
        if entry is None or _text(args, "date"):
            changes["event_date"] = resolve_event_date(
                _text(args, "date"), today_for(user_id)).isoformat()
        fields = {**(entry or {}), **changes}
        opened = action == "edit" and not changes  # the user edits it on the card
        if (action == "edit" and not opened
                and ports.data().journal_validate_fields(fields) == ports.data().journal_validate_fields(entry)):
            raise ports.InvalidInput(
                "Nothing to change: ask the user what to change. For a draft that "
                "is not saved yet, tell them to use its Edit button.")
    draft = ports.data().journal_create_draft(
        user_id, control.conversation_id, action, fields, entry_id, version,
        regenerating=not control.allow_writes,
        anchor=control.turn_anchor or 0,
        reusable=[made[0] for made in control.journal_drafts] if control.editing else None)
    if opened:
        draft["note"] = ("Nothing is changed yet: tell the user the entry is open on "
                         "its card to edit and save.")
    # An opened entry has nothing to apply, so it gets no "reply yes" line.
    made = (draft["draft_id"], "open" if opened else action, draft["title"])
    if made not in control.journal_drafts:
        control.journal_drafts.append(made)
    return {**draft, "status": "📔 Journal draft ready"}


def run(name: str, args: dict, user_id: int, control, gemini_client) -> dict:
    try:
        if name == "list_journal_entries":
            return _list(user_id, args, gemini_client)
        return _draft(user_id, name, args, control)
    except ports.InvalidInput as exc:
        return {"error": str(exc)}
