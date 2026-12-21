"""The journal tools. They only read, or leave a draft for the user to confirm."""

import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

from backend.llm.embeddings import QUERY_TASK_TYPE, embed_text, embedding_model
from backend.llm import ports, proposals
from backend.llm.journal_dates import period_range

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
    ids = ports.records().journal_matching_ids(
        user_id, start, end, _text(args, "category"), topic, vector, model)
    pages = max(1, -(-len(ids) // PAGE_SIZE))
    if page > pages:
        raise ports.InvalidInput(f"There are only {pages} pages.")
    chosen = ports.records().journal_get_entries(user_id, ids[(page - 1) * PAGE_SIZE:page * PAGE_SIZE])
    return {
        "entries": [{**entry, "content": shortened(entry["content"])} for entry in chosen],
        "page": page, "pages": pages, "total": len(ids),
    }


def _journal_result(proposal: dict, before: dict | None) -> dict:
    """What the model reads about a proposal."""
    result = {"proposal_id": proposal["proposal_id"], "action": proposal["action"],
              "entry_id": proposal["record_id"], **proposal["fields"]}
    if before is not None:
        result["before"] = before
    return result


_ASKED = {"title": "title", "category": "category", "date": "date"}


def _already_has(before: dict, asked: dict) -> str:
    """The refusal for an edit the saved entry already matches: the first
    sentence is for the user (the reply puts "Nothing was changed." before it),
    the last for the model (nodes._TO_THE_MODEL)."""
    shown = {"title": before["title"], "category": before["category"], "date": before["event_date"]}
    same = [f"{_ASKED[key]} {shown[key]}" for key in asked if key in _ASKED]
    if "content" in asked:
        same.append("the same text")
    if "tags" in asked:
        same.append("the same tags")
    return (f'"{before["title"]}" already has {", ".join(same) or "those details"}. '
            "Ask the user what to change instead.")


def _draft(user_id: int, name: str, args: dict, control, message: str = "") -> dict:
    if control is None or control.conversation_id is None:
        raise ports.InvalidInput("Journal changes need a saved chat.")
    if len(control.touched_proposals("journal")) >= MAX_DRAFTS_PER_REPLY:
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
        entry = ports.records().journal_get_entry(user_id, entry_id)
        if entry is None:
            return dict(_NOT_FOUND)
        version = ports.records().journal_entry_version(entry)
    before = None if entry is None else ports.records().journal_validate_fields(entry)
    if name == "delete_journal_entry":
        action, fields = "delete", before
    else:
        action = "create" if entry is None else "edit"
        if entry is None or _text(args, "date"):
            changes["date"] = _text(args, "date")
        fields = ports.records().normalize(
            user_id, "journal", action, {**(before or {}), **changes})
        opened = action == "edit" and not changes  # the user edits it on the card
        if action == "edit" and not opened and fields == before:
            raise ports.InvalidInput(_already_has(before, changes))
    regenerating = not control.allow_writes
    if action == "create":
        key = proposals.event_key(fields["event_date"], fields["title"])
        # A rerun may word the same entry differently: what this message saved
        # counts, not only an exact title on the same day.
        if proposals.saved_from_this_message(
                user_id, "journal", control, message) or regenerating and any(
                saved["title"].casefold() == fields["title"].casefold()
                for saved in ports.records().journal_get_entries(user_id, ports.records().journal_matching_ids(
                    user_id, date.fromisoformat(fields["event_date"]),
                    date.fromisoformat(fields["event_date"]), "", "", None, ""))):
            raise ports.InvalidInput("This entry is already saved. Say so.")
        for earlier in control.proposals:
            if (earlier["type"], earlier["action"]) != ("journal", "create") or proposals.event_key(
                    earlier["fields"]["event_date"], earlier["fields"]["title"]) != key:
                continue
            # A correction of the same event: the proposal takes the new words.
            earlier["fields"] = {**fields, "tags": fields["tags"] or earlier["fields"]["tags"]}
            earlier["summary"] = fields["title"]
            control.touch(earlier)
            return {**_journal_result(earlier, None), "status": "📔 Journal draft ready"}
        if key in control.dismissed:
            if not regenerating:
                raise ports.InvalidInput(
                    "You dismissed this entry earlier. Do not offer it again.")
            control.dismissed.remove(key)
    proposal = control.touch(proposals.new(
        "journal", action, fields, record_id=entry_id, base_version=version,
        summary=fields["title"], opened=opened,
        source_hash=proposals.message_source(control, message) if action == "create" else ""))
    result = _journal_result(proposal, before if action == "edit" else None)
    if opened:
        result["note"] = ("Nothing is changed yet: tell the user the entry is open on "
                          "its card to edit and save.")
    return {**result, "status": "📔 Journal draft ready"}


def run(name: str, args: dict, user_id: int, control, gemini_client,
        message: str = "") -> dict:
    try:
        if name == "list_journal_entries":
            return _list(user_id, args, gemini_client)
        result = _draft(user_id, name, args, control, message)
    except ports.InvalidInput as exc:
        result = {"error": str(exc)}
    if "error" in result and control is not None and name != "list_journal_entries":
        control.journal_errors.append(result["error"])  # for the reply (nodes.py)
    return result
