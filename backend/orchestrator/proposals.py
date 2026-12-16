"""The user's answers to journal, tracker and book cards, in the web app
(plan 2b, moved from chat's record_proposals.py): list, save or dismiss.

A turn that proposes a record parks its conversation's graph thread at
``confirm_records`` (backend/llm/graph/confirm.py). Listing reads the parked
state; a Save or Dismiss resumes the thread under the thread's lock, so two
answers to one card (a double click, two tabs) apply it once. The save itself
(``record_logic.apply``) runs once per proposal id, its retry key, in records.

The graph state lives in chat (its checkpoint RPCs) and so do the turn
markers; ``Backend`` reaches both, so tests can run them in process.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import weakref
from datetime import date
from typing import Protocol

from langgraph.types import Command

from backend.generated import chat_pb2
from backend.llm import ports
from backend.llm import proposals as proposal_rules
from backend.llm.graph.confirm import CONFIRM, EXPIRED, NOT_PENDING
from backend.llm.graph.graph import get_agent_graph
from backend.llm.journal_dates import format_day
from backend.llm.turn_control import TurnControl, journal_offer
from backend.orchestrator import record_logic
from backend.orchestrator.grpc_session import Identity, internal_metadata
from backend.orchestrator.llm_ports import RpcCheckpointSaver, turn_identity

logger = logging.getLogger(__name__)

_CARD_FIELDS = ("proposal_id", "type", "action", "record_id", "base_version", "fields",
                "summary", "created_at")
# Longer than a turn may run (180 s), so a live turn is never taken for dead.
TURN_MARKER_STALE_SECONDS = 240
_RPC_TIMEOUT_SECONDS = 30


class Backend(Protocol):
    def saver(self, who: Identity): ...
    def marker(self, who: Identity, conversation_id: int) -> dict | None: ...
    def clear_marker(self, who: Identity, conversation_id: int, request_id: str) -> None: ...


class ChatBackend:
    """Graph state and turn markers in chat, over its RPCs (a sync stub)."""

    def __init__(self, chat_sync) -> None:
        self._chat = chat_sync

    def saver(self, who: Identity) -> RpcCheckpointSaver:
        return RpcCheckpointSaver(self._chat, who)

    def marker(self, who: Identity, conversation_id: int) -> dict | None:
        found = self._chat.GetTurnMarker(
            chat_pb2.GetTurnMarkerRequest(conversation_id=conversation_id),
            metadata=internal_metadata(who.user_id, who.timezone),
            timeout=_RPC_TIMEOUT_SECONDS)
        if not found.request_id:
            return None
        return {"request_id": found.request_id, "started_at": found.started_at,
                "kind": found.kind or None}

    def clear_marker(self, who: Identity, conversation_id: int, request_id: str) -> None:
        self._chat.EndTurn(
            chat_pb2.EndTurnRequest(conversation_id=conversation_id, request_id=request_id,
                                    forget=False),
            metadata=internal_metadata(who.user_id, who.timezone),
            timeout=_RPC_TIMEOUT_SECONDS)


_backend: Backend | None = None


def use(backend: Backend | None) -> None:
    """Set the process's backend (main.py at startup; tests)."""
    global _backend
    _backend = backend


def _get() -> Backend:
    if _backend is None:
        raise RuntimeError("Card answers are not set up.")
    return _backend


def thread_id_for(user_id: int, conversation_id: int) -> str:
    return f"{int(user_id)}:{int(conversation_id)}"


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


def _config(who: Identity, conversation_id: int) -> dict:
    return {"configurable": {
        "thread_id": thread_id_for(who.user_id, conversation_id),
        "app_context": {
            "user_id": who.user_id, "conversation_id": conversation_id, "data": None,
            "control": TurnControl(conversation_id=conversation_id), "can_park": True,
        },
    }}


def _graph(who: Identity):
    return get_agent_graph(_get().saver(who))


async def _parked(who: Identity, conversation_id: int) -> list[dict]:
    """The thread's pending proposals (expired ones left out)."""
    with turn_identity(who):
        state = await _graph(who).aget_state(_config(who, conversation_id))
    if CONFIRM not in (state.next or ()):
        return []
    now = time.time()
    return [p for p in state.values.get("proposals") or []
            if not proposal_rules.expired(p, now)]


def _card(who: Identity, proposal: dict) -> dict:
    with turn_identity(who):
        before = record_logic.card_before(who.user_id, proposal)
    return {**{name: proposal.get(name) for name in _CARD_FIELDS},
            "before": before, "unchanged": bool(proposal.get("opened"))}


async def list_pending(who: Identity, conversation_id: int) -> list[dict]:
    if not await _settled(who, conversation_id):
        return []
    parked = await _parked(who, conversation_id)
    return [await asyncio.to_thread(_card, who, p) for p in parked]


def _refused(proposal_id: str, message: str) -> dict:
    return {"proposal_id": proposal_id, "status": "refused", "message": message,
            "record": None}


async def resolve(who: Identity, conversation_id: int, proposal_id: str, decision: str,
                  edits: dict | None, request_id: str = "") -> dict:
    """Save or dismiss one pending proposal: {proposal_id, status, message, record}."""
    if decision not in ("save", "dismiss"):
        raise ports.InvalidInput("The decision must be save or dismiss.")
    if not await _settled(who, conversation_id, request_id):
        return _refused(proposal_id, NOT_PENDING)
    thread = thread_id_for(who.user_id, conversation_id)
    async with _thread_lock(thread):
        with turn_identity(who):
            graph, config = _graph(who), _config(who, conversation_id)
            state = await graph.aget_state(config)
            parked = ((state.values.get("proposals") or [])
                      if CONFIRM in (state.next or ()) else [])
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
            await asyncio.to_thread(_get().saver(who).keep_latest, thread)
    logger.info("Record proposal answered type=%s action=%s status=%s user_id=%d",
                proposal["type"], proposal["action"], outcome["status"], who.user_id)
    return outcome


async def seed_pending(who: Identity, conversation_id: int, pending: list[dict]) -> None:
    """Park the conversation with `pending` proposals, as a turn would
    (the evaluation script and tests seed cards this way)."""
    from backend.llm.graph.confirm import PARK

    with turn_identity(who):
        graph, config = _graph(who), _config(who, conversation_id)
        await graph.aupdate_state(config, {"proposals": list(pending)}, as_node=PARK)
        await graph.ainvoke(None, config)  # on to the interrupt, as a turn goes


async def end_turn(who: Identity, conversation_id: int, request_id: str, forget: bool) -> None:
    """A turn ended without a saved reply (failed, stopped or refused)."""
    if forget:
        await forget_thread(who, conversation_id)
    await asyncio.to_thread(_get().clear_marker, who, conversation_id, request_id)


async def _settled(who: Identity, conversation_id: int, own_request_id: str = "") -> bool:
    """Whether the chat's parked cards may be shown or answered: no turn is
    running, the running one is the asker's own, or its reply is saved. A
    marker past any turn's lifetime is a turn that died: its thread is dropped."""
    marker = await asyncio.to_thread(_get().marker, who, conversation_id)
    if marker is None or marker["request_id"] == own_request_id:
        return True
    if marker["kind"] == "reply":
        await asyncio.to_thread(_get().clear_marker, who, conversation_id,
                                marker["request_id"])
        return True
    if time.time() - marker["started_at"] > TURN_MARKER_STALE_SECONDS:
        await end_turn(who, conversation_id, marker["request_id"], forget=True)
        return True
    return False


async def forget_thread(who: Identity, conversation_id: int) -> None:
    """Drop the conversation's saved state (a failed or stopped turn)."""
    thread = thread_id_for(who.user_id, conversation_id)
    async with _thread_lock(thread):
        await asyncio.to_thread(_get().saver(who).delete_thread, thread)


# Typed "yes" and "no" answers to the one journal card the last reply offered.
_YES = {"yes", "yes please"}
_NO = {"no"}
_DONE = {
    "create": "📔 Saved to your journal",
    "edit": "📔 Journal entry updated",
    "delete": "🗑️ Journal entry deleted",
}


async def typed_answer(
    who: Identity, conversation_id: int, message: str, history: list[dict[str, str]],
    request_id: str = "",
) -> str | None:
    """Act on a typed answer and return the reply; None leaves it to the model."""
    word = message.strip().rstrip(".!").strip().lower()
    if word not in _YES | _NO or not history or history[-1]["role"] != "assistant":
        return None
    if not await _settled(who, conversation_id, request_id):
        return None
    offered = [p for p in await _parked(who, conversation_id)
               if p["type"] == "journal" and not p.get("opened")
               and history[-1]["content"].endswith(
                   journal_offer(p["fields"]["title"], p["action"]))]
    if not offered:
        return None
    proposal = offered[-1]
    outcome = await resolve(who, conversation_id, proposal["proposal_id"],
                            "dismiss" if word in _NO else "save", None, request_id)
    if outcome["status"] == "dismissed":
        return ("Dismissed. Nothing was saved." if proposal["action"] == "create"
                else "Nothing was changed.")
    if outcome["status"] == "refused":
        return None if outcome["message"] == NOT_PENDING else outcome["message"]
    done = outcome["record"]
    day = format_day(date.fromisoformat(done["event_date"]))
    return f"{_DONE[done['action']]}: {done['title']} ({day})"
