"""The books specialist's tools: draft a book the user finished, list saved
books, and ask to change or delete one. Nothing is saved here: every change
waits for its card (records refuses it if books are switched off by then, or
if the book changed since the card was made)."""

from __future__ import annotations

from backend.llm import ports, proposals

DRAFT_READY = "📚 Book draft ready"
CHANGE_READY = "📚 Book change ready"
DELETE_READY = "🗑️ Delete card ready"
MAX_DRAFTS_PER_REPLY = 5
MAX_LISTED = 50
# Regenerate looks this far back for a book this chat already saved.
SAVED_LOOKBACK = 100
_FIELDS = ("title", "author", "finished_on", "rating")


def _fields(book: dict) -> dict:
    return {name: book[name] for name in _FIELDS}


def _list(user_id: int) -> dict:
    return {"books": [{"book_id": book["id"], **_fields(book)}
                      for book in ports.records().book_list(user_id, None, None)[:MAX_LISTED]]}


def _saved_here(user_id: int, control, title: str) -> dict | None:
    """A book this chat already saved with this title (any case)."""
    for book in ports.records().book_list(user_id, None, None)[:SAVED_LOOKBACK]:
        if (book.get("conversation_id") == control.conversation_id
                and book["title"].casefold() == title.casefold()):
            return book
    return None


def _book(user_id: int, book_id: int) -> dict:
    book = ports.records().book_get(user_id, book_id)
    if book is None:
        raise ports.InvalidInput("That book was not found.")
    return book


_LABELS = {"title": "title", "author": "author", "rating": "rating", "date": "finish date"}


def _already_has(before: dict, asked: dict) -> str:
    """The refusal for a change the saved book already matches: its first part
    is for the user (the reply puts "Nothing was changed." before it), the last
    sentence for the model (nodes._TO_THE_MODEL)."""
    shown = {"title": before["title"], "author": before["author"],
             "rating": before["rating"], "date": before["finished_on"]}
    same = ", ".join(f"{_LABELS[key]} {shown[key]}" for key in asked) or "those details"
    return f'"{before["title"]}" already has {same}. Ask the user what to change instead.'


def _change(name: str, args: dict, user_id: int, control) -> dict:
    """An edit or delete card for a saved book; nothing changes until it is confirmed."""
    book = _book(user_id, args["book_id"])
    before = _fields(book)
    if name == "delete_book":
        action, fields, status = "delete", before, f"{DELETE_READY}: {before['title']}"
    else:
        changes = {key: args[key] for key in ("title", "author", "rating", "date") if key in args}
        fields = ports.records().normalize(user_id, "book", "create", {**before, **changes})
        if fields == before:
            raise ports.InvalidInput(_already_has(before, changes))
        action, status = "edit", CHANGE_READY
    proposal = control.touch(proposals.new(
        "book", action, fields, record_id=book["id"], base_version=book["version"],
        summary=fields["title"]))
    result = {"proposal_id": proposal["proposal_id"], "action": action,
              "book_id": book["id"], **fields, "status": status}
    if action == "edit":
        result["before"] = before  # so the reply can say what changes
    if action == "delete":
        result["note_for_you"] = ("Nothing is deleted until the user presses Delete book "
                                  "on the card. Say so in one short sentence.")
    return result


def run(name: str, args: dict, user_id: int, control, message: str = "") -> dict:
    try:
        if name == "list_books":
            return _list(user_id)
        if control is None or control.conversation_id is None:
            raise ports.InvalidInput("Books need a saved chat.")
        if len(control.touched_proposals("book")) >= MAX_DRAFTS_PER_REPLY:
            raise ports.InvalidInput(
                f"Only {MAX_DRAFTS_PER_REPLY} books can be drafted in one reply. "
                "Tell the user which were left out.")
        if name != "propose_book_record":
            return _change(name, args, user_id, control)
        fields = ports.records().normalize(user_id, "book", "create", {
            name: args[name] for name in ("title", "author", "rating", "date") if name in args})
        # A regenerated reply re-answers a message whose card may be saved by
        # now, perhaps under another wording: what the message saved counts.
        # Without a message hash (no anchor), fall back to the title in this chat.
        if not control.allow_writes and (
                proposals.saved_from_this_message(user_id, "book", control, message)
                if proposals.message_source(control, message)
                else _saved_here(user_id, control, fields["title"])):
            return {**fields, "status": "Already saved",
                    "note_for_you": "This book is already saved from this message. "
                                    "Make nothing new; say it is already saved."}
    except (ports.InvalidInput, ports.RecordsUnavailable) as exc:
        message = str(exc) or "Books cannot be drafted right now."
        if control is not None:
            control.book_errors.append(message)
        return {"error": message}
    for earlier in control.proposals:
        if earlier["type"] == "book" and earlier["action"] == "create" and (
                earlier["fields"]["title"].casefold() == fields["title"].casefold()):
            earlier["fields"], earlier["summary"] = fields, fields["title"]
            control.touch(earlier)
            return {"proposal_id": earlier["proposal_id"], **fields, "status": DRAFT_READY}
    proposal = control.touch(proposals.new("book", "create", fields, summary=fields["title"],
                                           source_hash=proposals.message_source(control, message)))
    return {"proposal_id": proposal["proposal_id"], **fields, "status": DRAFT_READY}
