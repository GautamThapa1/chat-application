"""Turn markers and dropped threads for record proposals in chat.

The web app lists and answers journal, tracker and book cards (plan 2b,
backend/orchestrator/proposals.py), over chat's checkpoint RPCs. Chat still
marks the turn running on a chat (GetTurnContext), clears the marker when a
turn ends without a reply (EndTurn), and drops a thread under its lock.
"""

from __future__ import annotations

import asyncio
import contextlib
import weakref

from backend.chat import db
from backend.chat.checkpoint_store import agent_saver, thread_id_for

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


async def forget_thread(user_id: int, conversation_id: int) -> None:
    """Drop the conversation's saved state (a failed or stopped turn)."""
    thread = thread_id_for(user_id, conversation_id)
    async with _thread_lock(thread):
        await asyncio.to_thread(agent_saver().delete_thread, thread)
