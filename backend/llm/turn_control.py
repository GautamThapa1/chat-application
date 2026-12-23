"""Per-turn rules that travel from ChatService to the agent and its tools."""

import re
import threading
import time
from dataclasses import dataclass, field


class TurnStopped(Exception):
    """The user pressed Stop, so no new work may start."""


class TurnTimedOut(Exception):
    """The turn ran past its time limit."""


# A reply that points the user at a card ("Press Apply on the card", "Book
# change ready"). The model can write that without making one (seen live on
# Regenerate, which may not change or delete), so code checks it.
_CARD_CLAIM = re.compile(
    r"\bon (?:the|each|both|your|these) cards?\b|\b(?:draft|change|card) ready\b"
    r"|\bcheck (?:the|each|both|your|these) cards?\b|\bready to save\b"
    r"|\bready to confirm\b|\bwaiting for you to confirm\b",
    re.IGNORECASE)


def claims_a_card(reply: str) -> bool:
    """True if the reply points the user at a card or says one is ready."""
    return bool(_CARD_CLAIM.search(reply))


MAX_CHANGE_LINES = 8
NO_CARD_NOTE = "No card was made for this reply, so there is nothing to press. Please ask again."
NO_CARD_ON_REGENERATE = (
    "A regenerated answer cannot change or delete anything, so no card was made "
    "and there is nothing to press. Send the request again as a new message if "
    "you still want it.")

_OFFERS = {
    "create": 'to save it or "no" to dismiss it.',
    "edit": 'to apply the change or "no" to keep the entry as it is.',
    "delete": 'to delete the entry or "no" to keep it.',
}


def journal_offer(title: str, action: str) -> str:
    """The line that lets a typed "yes" or "no" answer one draft."""
    name = " ".join(title.split())
    return f'Journal draft "{name}" is waiting: reply "yes" {_OFFERS[action]}'


@dataclass(frozen=True)
class TurnControl:
    allow_writes: bool = True
    can_confirm: bool = False
    conversation_id: int | None = None
    # Last saved message before this turn's prompt (0 if none). Resending or
    # editing the prompt gives the same value, so creates are not repeated.
    turn_anchor: int | None = None
    # Anchor used for create keys; None means turn_anchor.
    create_anchor: int | None = None
    # Tells this turn's message from others on the same anchor (db.turn_seed).
    create_seed: str = ""
    # Creates used so far this turn, by tool: the next one takes the next slot.
    create_slots: dict[str, int] = field(default_factory=dict)
    # Canonical [tool, arguments] -> key already used this turn, so the same
    # call twice in one turn is one item.
    create_keys: dict[str, str] = field(default_factory=dict)
    # (operation, item id) of every item a create returned this turn: a rerun
    # never revises one twice (db.run_turn_create).
    claimed_items: set = field(default_factory=set)
    cancelled: threading.Event = field(default_factory=threading.Event)
    deadline: float | None = None  # time.monotonic() value
    time_context: str = ""  # "today is ..." line added to the system prompt
    # Delete-all cards this reply asked for (clear_notes, clear_tasks,
    # clear_trackers): kept when the reply is saved, older ones dropped.
    clear_cards: list = field(default_factory=list)

    # Changes refused for being over a limit and not run since.
    not_run: set = field(default_factory=set)
    # Lists and searches refused because the reply had no tool rounds left.
    reads_cut: set = field(default_factory=set)

    # Record proposals (journal, tracker) waiting for the user: those carried
    # from the chat's last turn plus those this one makes. Only the ones in
    # `touched` (made or corrected by this turn) stay pending after it.
    proposals: list = field(default_factory=list)
    touched: list = field(default_factory=list)
    # Hashes of journal events the user dismissed in this chat.
    dismissed: list = field(default_factory=list)
    # ("proposal" | "record", id) this reply already made or matched as a repeat.
    tracker_seen: set = field(default_factory=set)
    # What each refused tracker call told the model this turn (for the reply
    # the application writes when the model claims a card none of them made).
    tracker_errors: list = field(default_factory=list)
    # The same for book calls (book_tools.run), for the books reply.
    book_errors: list = field(default_factory=list)
    # And for journal draft calls (journal_tools.run).
    journal_errors: list = field(default_factory=list)
    # One plain line per thing this turn's tools changed (change_lines.py);
    # written under the reply by closing_text.
    changes: list = field(default_factory=list)
    # {"block_memory": True} in a journal turn that did not ask to remember.
    journal_turn: dict = field(default_factory=dict)

    # {"task_id": {ids}, ...}: ids that list, search or create results gave
    # this turn. A change by id must use one of them (gemini_chat._unseen_id).
    seen_ids: dict = field(default_factory=dict)
    # The news sources this turn's searches numbered, in order: code turns the
    # model's [n] into links (citations.py); the model never sees a link.
    news_sources: list = field(default_factory=list)
    # What document searches and reads found this turn: {"hits": passages in
    # all, "pending": documents still being indexed}; empty if none ran.
    document_state: dict = field(default_factory=dict)
    # document_id -> what read_document covered (document_tools.coverage_note).
    document_reads: dict = field(default_factory=dict)
    # Text shown from the user's documents: words in it are not the
    # assistant's own claims (closing_text).
    quoted: list = field(default_factory=list)
    # The tasks specialist's {"snapshot", "at"} for this turn (Task 6b).
    task_snapshot: dict = field(default_factory=dict)

    # Memories a web answer of this turn was not checked against. Here and not in
    # the graph state, which is saved: a deleted memory must not stay there.
    unchecked_memories: list = field(default_factory=list)

    # Parts of the message the router had no room for.
    skipped: list = field(default_factory=list)
    # True while an edited message is being answered.
    editing: bool = False

    def closing_text(self, reply: str = "") -> str:
        """What the application itself adds at the very end of the reply,
        whose text so far is `reply`."""
        parts = []
        for text in self.quoted:
            reply = reply.replace(text, "")
        if claims_a_card(reply) and not (self.touched or self.clear_cards):
            parts.append(NO_CARD_NOTE if self.allow_writes else NO_CARD_ON_REGENERATE)
        if self.skipped:
            parts.insert(0, (
                "I can only handle 3 parts of a message at once, so I did not do: "
                f"{', '.join(self.skipped)}. Please ask for that again."
            ))
        if self.reads_cut:
            parts.insert(0, (
                "I could not look everything up in one reply. "
                "If an answer is missing, ask me that part again."
            ))
        if self.not_run:
            parts.insert(0, (
                "Some actions were not run because there were too many at once. "
                "Check what was saved and ask me again for anything missing."
            ))
        if self.changes:
            lines = list(dict.fromkeys(self.changes))
            if len(lines) > MAX_CHANGE_LINES:
                lines = [*lines[:MAX_CHANGE_LINES], f"and {len(lines) - MAX_CHANGE_LINES} more changes"]
            parts.append("\n".join(f"- {line}" for line in lines))
        made = self.touched_proposals("journal")
        if len(made) == 1 and not made[0].get("opened"):
            parts.append(journal_offer(made[0]["fields"]["title"], made[0]["action"]))
        return "\n\n".join(part for part in parts if part)

    def touched_proposals(self, kind: str | None = None) -> list[dict]:
        """The proposals this turn made or corrected, oldest first."""
        return [p for p in self.proposals if p["proposal_id"] in self.touched
                and (kind is None or p["type"] == kind)]

    def touch(self, proposal: dict) -> dict:
        if proposal not in self.proposals:
            self.proposals.append(proposal)
        if proposal["proposal_id"] not in self.touched:
            self.touched.append(proposal["proposal_id"])
        return proposal

    def checkpoint(self) -> None:
        """Raise TurnStopped if cancelled, else TurnTimedOut if past the deadline."""
        if self.cancelled.is_set():
            raise TurnStopped
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TurnTimedOut
