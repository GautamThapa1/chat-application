"""The user's answers to journal and tracker cards: list, save or dismiss.

A turn that proposes a record parks its conversation's graph thread at
``confirm_records`` (backend/llm/graph/confirm.py). Listing reads the parked
state; a Save or Dismiss resumes the thread under the thread's lock, so two
answers to one card (a double click, two tabs) apply it once. The save itself
(``apply``) runs once per proposal id, its retry key, in the records service.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import weakref
from datetime import date

from langgraph.types import Command

from backend.chat import books, db, journal, trackers
from backend.chat.checkpoint_store import agent_saver, thread_id_for
from backend.llm import proposals as proposal_rules
from backend.llm.graph.confirm import CONFIRM, EXPIRED, NOT_PENDING
from backend.llm.graph.graph import get_agent_graph
from backend.llm.journal_dates import format_day
from backend.llm.turn_control import TurnControl, journal_offer

logger = logging.getLogger(__name__)

_CARD_FIELDS = ("proposal_id", "type", "action", "record_id", "base_version", "fields",
                "summary", "created_at")


def apply(user_id: int, conversation_id: int, proposal: dict, edits: dict | None) -> dict:
    """Save one proposal in records exactly once (its id is the retry key);
    raises db.InvalidInput for the card, ports.RecordsUnavailable if records
    cannot be reached."""
    if proposal["type"] == "journal":
        return journal.apply_proposal(user_id, conversation_id, proposal, edits)
    if proposal["type"] == "book":
        return books.apply_proposal(user_id, conversation_id, proposal, edits)
    return trackers.apply_proposal(user_id, conversation_id, proposal, edits)


# One lock per thread, per event loop (an asyncio lock belongs to one loop).
_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary())


@contextlib.asynccontextmanager
async def _thread_lock(thread: str):
    locks = _locks.setdefault(asyncio.get_running_loop(), {})
    lock = locks.setdefault(thread, asyncio.Lock())
    try:
        async with lock:
            yield
    finally:
        if not lock.locked() and not getattr(lock, "_waiters", None) and locks.get(thread) is lock:
            del locks[thread]


def _config(user_id: int, conversation_id: int) -> dict:
    return {"configurable": {
        "thread_id": thread_id_for(user_id, conversation_id),
        "app_context": {
            "user_id": user_id, "conversation_id": conversation_id, "data": None,
            "control": TurnControl(conversation_id=conversation_id), "can_park": True,
        },
    }}


def _graph():
    return get_agent_graph(agent_saver())


async def _parked(user_id: int, conversation_id: int) -> list[dict]:
    """The thread's pending proposals (expired ones left out)."""
    state = await _graph().aget_state(_config(user_id, conversation_id))
    if CONFIRM not in (state.next or ()):
        return []
    now = time.time()
    return [p for p in state.values.get("proposals") or []
            if not proposal_rules.expired(p, now)]


def _card(user_id: int, proposal: dict) -> dict:
    store = {"journal": journal, "book": books}.get(proposal["type"], trackers)
    return {**{name: proposal.get(name) for name in _CARD_FIELDS},
            "before": store.card_before(user_id, proposal),
            "unchanged": bool(proposal.get("opened"))}


async def list_pending(user_id: int, conversation_id: int) -> list[dict]:
    if not await _settled(user_id, conversation_id):
        return []
    parked = await _parked(user_id, conversation_id)
    return [await asyncio.to_thread(_card, user_id, p) for p in parked]


def _refused(proposal_id: str, message: str) -> dict:
    return {"proposal_id": proposal_id, "status": "refused", "message": message,
            "record": None}


async def resolve(user_id: int, conversation_id: int, proposal_id: str, decision: str,
                  edits: dict | None, request_id: str = "") -> dict:
    """Save or dismiss one pending proposal: {proposal_id, status, message, record}."""
    if decision not in ("save", "dismiss"):
        raise db.InvalidInput("The decision must be save or dismiss.")
    if not await _settled(user_id, conversation_id, request_id):
        return _refused(proposal_id, NOT_PENDING)
    thread = thread_id_for(user_id, conversation_id)
    async with _thread_lock(thread):
        graph, config = _graph(), _config(user_id, conversation_id)
        state = await graph.aget_state(config)
        parked = (state.values.get("proposals") or []) if CONFIRM in (state.next or ()) else []
        proposal = next((p for p in parked if p["proposal_id"] == proposal_id), None)
        if proposal is None:
            return _refused(proposal_id, NOT_PENDING)
        if proposal_rules.expired(proposal, time.time()):
            return _refused(proposal_id, EXPIRED)
        await graph.ainvoke(Command(resume={
            "proposal_id": proposal_id, "decision": decision, "edits": edits or None,
        }), config)
        outcome = (await graph.aget_state(config)).values.get("last_outcome") or _refused(
            proposal_id, NOT_PENDING)
        await asyncio.to_thread(agent_saver().keep_latest, thread)
    logger.info("Record proposal answered type=%s action=%s status=%s user_id=%d",
                proposal["type"], proposal["action"], outcome["status"], user_id)
    return outcome


async def seed_pending(user_id: int, conversation_id: int, pending: list[dict]) -> None:
    """Park the conversation with `pending` proposals, as a turn would
    (the evaluation script seeds cards from earlier messages this way)."""
    from backend.llm.graph.confirm import PARK

    graph, config = _graph(), _config(user_id, conversation_id)
    await graph.aupdate_state(config, {"proposals": list(pending)}, as_node=PARK)
    await graph.ainvoke(None, config)  # on to the interrupt, as a turn goes


# Longer than a turn may run (180 s), so a live turn is never taken for dead.
TURN_MARKER_STALE_SECONDS = 240


async def begin_turn(user_id: int, conversation_id: int, request_id: str) -> None:
    """A turn starts on this chat (GetTurnContext). A marker left by another
    request means that turn died without ending (one reply per chat runs at a
    time): its parked cards were never offered, so its thread is dropped."""
    previous = await asyncio.to_thread(db.set_turn_marker, user_id, conversation_id, request_id)
    if previous and previous["request_id"] != request_id:
        kind = await asyncio.to_thread(
            db.turn_marker_kind, user_id, conversation_id, previous["request_id"])
        if kind != "reply":
            await forget_thread(user_id, conversation_id)


async def end_turn(user_id: int, conversation_id: int, request_id: str, forget: bool) -> None:
    """A turn ended without a saved reply (failed, stopped or refused)."""
    if forget:
        await forget_thread(user_id, conversation_id)
    await asyncio.to_thread(db.clear_turn_marker, user_id, conversation_id, request_id)


async def _settled(user_id: int, conversation_id: int, own_request_id: str = "") -> bool:
    """Whether the chat's parked cards may be shown or answered: no turn is
    running, the running one is the asker's own, or its reply is saved. A
    marker past any turn's lifetime is a turn that died: its thread is dropped."""
    marker = await asyncio.to_thread(db.turn_marker, user_id, conversation_id)
    if marker is None or marker["request_id"] == own_request_id:
        return True
    if marker["kind"] == "reply":
        await asyncio.to_thread(db.clear_turn_marker, user_id, conversation_id,
                                marker["request_id"])
        return True
    if time.time() - marker["started_at"] > TURN_MARKER_STALE_SECONDS:
        await end_turn(user_id, conversation_id, marker["request_id"], forget=True)
        return True
    return False


async def forget_thread(user_id: int, conversation_id: int) -> None:
    """Drop the conversation's saved state (a failed or stopped turn)."""
    thread = thread_id_for(user_id, conversation_id)
    async with _thread_lock(thread):
        await asyncio.to_thread(agent_saver().delete_thread, thread)


# Typed "yes" and "no" answers to the one journal card the last reply offered.
_YES = {"yes", "yes please"}
_NO = {"no"}
_DONE = {
    "create": "📔 Saved to your journal",
    "edit": "📔 Journal entry updated",
    "delete": "🗑️ Journal entry deleted",
}


async def typed_answer(
    user_id: int, conversation_id: int, message: str, history: list[dict[str, str]],
    request_id: str = "",
) -> str | None:
    """Act on a typed answer and return the reply; None leaves it to the model."""
    word = message.strip().rstrip(".!").strip().lower()
    if word not in _YES | _NO or not history or history[-1]["role"] != "assistant":
        return None
    if not await _settled(user_id, conversation_id, request_id):
        return None
    offered = [p for p in await _parked(user_id, conversation_id)
               if p["type"] == "journal" and not p.get("opened")
               and history[-1]["content"].endswith(
                   journal_offer(p["fields"]["title"], p["action"]))]
    if not offered:
        return None
    proposal = offered[-1]
    outcome = await resolve(user_id, conversation_id, proposal["proposal_id"],
                            "dismiss" if word in _NO else "save", None, request_id)
    if outcome["status"] == "dismissed":
        return ("Dismissed. Nothing was saved." if proposal["action"] == "create"
                else "Nothing was changed.")
    if outcome["status"] == "refused":
        return None if outcome["message"] == NOT_PENDING else outcome["message"]
    done = outcome["record"]
    day = format_day(date.fromisoformat(done["event_date"]))
    return f"{_DONE[done['action']]}: {done['title']} ({day})"
