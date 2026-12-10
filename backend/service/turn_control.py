"""Per-turn rules that travel from ChatService to the agent and its tools."""

import threading
import time
from dataclasses import dataclass, field


class TurnStopped(Exception):
    """The user pressed Stop, so no new work may start."""


class TurnTimedOut(Exception):
    """The turn ran past its time limit."""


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

    # Tool calls refused for being over a limit and not run since.
    not_run: set = field(default_factory=set)

    # (draft_id, action, title) of the journal drafts this reply made.
    journal_drafts: list = field(default_factory=list)
    # Ids of the tracker drafts this reply made or corrected.
    tracker_drafts: list = field(default_factory=list)
    # ("draft" | "record", id) this reply already made or matched as a repeat.
    tracker_seen: set = field(default_factory=set)
    # {"block_memory": True} in a journal turn that did not ask to remember.
    journal_turn: dict = field(default_factory=dict)

    # {"task_id": {ids}, ...}: ids that list, search or create results gave
    # this turn. A change by id must use one of them (gemini_chat._unseen_id).
    seen_ids: dict = field(default_factory=dict)

    # Parts of the message the router had no room for.
    skipped: list = field(default_factory=list)
    # True while an edited message is being answered.
    editing: bool = False

    def closing_text(self) -> str:
        """What the application itself adds at the very end of the reply."""
        parts = []
        if self.skipped:
            parts.insert(0, (
                "I can only handle 3 parts of a message at once, so I did not do: "
                f"{', '.join(self.skipped)}. Please ask for that again."
            ))
        if self.not_run:
            parts.insert(0, (
                "Some actions were not run because there were too many at once. "
                "Check what was saved and ask me again for anything missing."
            ))
        if len(self.journal_drafts) == 1 and self.journal_drafts[0][1] in _OFFERS:
            _, action, title = self.journal_drafts[0]
            parts.append(journal_offer(title, action))
        return "\n\n".join(part for part in parts if part)

    def checkpoint(self) -> None:
        """Raise TurnStopped if cancelled, else TurnTimedOut if past the deadline."""
        if self.cancelled.is_set():
            raise TurnStopped
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TurnTimedOut
