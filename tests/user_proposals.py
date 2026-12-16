"""The web app's card answers called with a user id, as chat's old
record_proposals module was (tests that drive the graph in process)."""

import time  # noqa: F401  (tests patch time.time through this module)

from backend.orchestrator import proposals as _answers
from backend.orchestrator import record_logic
from backend.orchestrator.grpc_session import Identity

TURN_MARKER_STALE_SECONDS = _answers.TURN_MARKER_STALE_SECONDS


def _who(user_id: int) -> Identity:
    return Identity(user_id=int(user_id), timezone="UTC")


async def list_pending(user_id, conversation_id):
    return await _answers.list_pending(_who(user_id), conversation_id)


async def resolve(user_id, conversation_id, proposal_id, decision, edits, request_id=""):
    return await _answers.resolve(_who(user_id), conversation_id, proposal_id, decision,
                                  edits, request_id)


async def typed_answer(user_id, conversation_id, message, history, request_id=""):
    return await _answers.typed_answer(_who(user_id), conversation_id, message, history,
                                       request_id)


async def forget_thread(user_id, conversation_id):
    await _answers.forget_thread(_who(user_id), conversation_id)


async def end_turn(user_id, conversation_id, request_id, forget):
    await _answers.end_turn(_who(user_id), conversation_id, request_id, forget)


async def _parked(user_id, conversation_id):
    return await _answers._parked(_who(user_id), conversation_id)


async def seed_pending(user_id, conversation_id, pending):
    await _answers.seed_pending(_who(user_id), conversation_id, pending)


def apply(user_id, conversation_id, proposal, edits):
    return record_logic.apply(user_id, conversation_id, proposal, edits)
