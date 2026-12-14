"""The books specialist's tool: draft a book the user finished. Nothing is
saved here: the draft waits for its card (records refuses it if books are
switched off by then)."""

from __future__ import annotations

from backend.llm import ports, proposals

DRAFT_READY = "📚 Book draft ready"
MAX_DRAFTS_PER_REPLY = 5


def run(name: str, args: dict, user_id: int, control) -> dict:
    try:
        if control is None or control.conversation_id is None:
            raise ports.InvalidInput("Books need a saved chat.")
        if len(control.touched_proposals("book")) >= MAX_DRAFTS_PER_REPLY:
            raise ports.InvalidInput(
                f"Only {MAX_DRAFTS_PER_REPLY} books can be drafted in one reply. "
                "Tell the user which were left out.")
        fields = ports.records().normalize(user_id, "book", "create", {
            name: args[name] for name in ("title", "author", "rating", "date") if name in args})
    except (ports.InvalidInput, ports.RecordsUnavailable) as exc:
        message = str(exc) or "Books cannot be drafted right now."
        return {"error": message}
    for earlier in control.proposals:
        if earlier["type"] == "book" and (
                earlier["fields"]["title"].casefold() == fields["title"].casefold()):
            earlier["fields"], earlier["summary"] = fields, fields["title"]
            control.touch(earlier)
            return {"proposal_id": earlier["proposal_id"], **fields, "status": DRAFT_READY}
    proposal = control.touch(proposals.new("book", "create", fields, summary=fields["title"]))
    return {"proposal_id": proposal["proposal_id"], **fields, "status": DRAFT_READY}
