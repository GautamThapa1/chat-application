"""Journal and tracker saves wait here for the user's answer.

After the last specialist, ``park_records`` keeps the proposals this turn made
or corrected in the graph state (and drops the conversation from it), and
``confirm_records`` stops at an ``interrupt()``. A card's Save or Dismiss
resumes the thread with ``{proposal_id, decision, edits}``: the node applies
that one proposal (its id is the save's retry key), records ``last_outcome``
and waits again while others remain.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import interrupt

from backend.llm import ports, proposals as proposal_rules
from backend.llm.graph.nodes import app_context_from
from backend.llm.graph.state import AgentState

PARK = "park_records"
CONFIRM = "confirm_records"
NOT_PENDING = "This draft is no longer pending."
EXPIRED = "This draft expired."
UNAVAILABLE = "Could not save right now. Try again."


async def park_records_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    app_context = app_context_from(config)
    control = app_context["control"]
    kept = [p for p in control.touched_proposals() if not proposal_rules.expired(p)]
    if not kept or not app_context.get("can_park"):
        return {"proposals": [], "dismissed": list(control.dismissed)}
    # The parked state outlives the turn: it keeps no conversation text.
    return {
        "proposals": kept,
        "dismissed": list(control.dismissed),
        "contents": [],
        "agent_contents": [],
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        "last_outcome": None,
    }


def after_park(state: AgentState) -> str:
    return CONFIRM if state.get("proposals") else END


def _outcome(proposal_id: str, status: str, message: str = "", record=None) -> dict:
    return {"proposal_id": proposal_id, "status": status, "message": message,
            "record": record}


async def confirm_records_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    answer = interrupt({"proposals": [p["proposal_id"] for p in state.get("proposals", [])]})
    app_context = app_context_from(config)
    pending = list(state.get("proposals", []))
    proposal_id = str(answer.get("proposal_id", ""))
    proposal = next((p for p in pending if p["proposal_id"] == proposal_id), None)
    if proposal is None:
        return {"last_outcome": _outcome(proposal_id, "refused", NOT_PENDING)}
    rest = [p for p in pending if p is not proposal]
    if proposal_rules.expired(proposal):
        return {"proposals": rest, "last_outcome": _outcome(proposal_id, "refused", EXPIRED)}
    if answer.get("decision") == "dismiss":
        dismissed = list(state.get("dismissed", []))
        if (proposal["type"], proposal["action"]) == ("journal", "create"):
            dismissed.append(proposal_rules.event_key(
                proposal["fields"]["event_date"], proposal["fields"]["title"]))
        return {"proposals": rest, "dismissed": dismissed,
                "last_outcome": _outcome(proposal_id, "dismissed")}
    data = app_context.get("data") or ports.data()
    try:
        record = await asyncio.to_thread(
            data.apply_record_proposal, app_context["user_id"],
            app_context["conversation_id"], proposal, answer.get("edits") or None)
    except ports.InvalidInput as exc:
        return {"last_outcome": _outcome(proposal_id, "refused", str(exc))}
    except ports.RecordsUnavailable:
        return {"last_outcome": _outcome(proposal_id, "refused", UNAVAILABLE)}
    return {"proposals": rest, "last_outcome": _outcome(proposal_id, "saved", record=record)}


def after_confirm(state: AgentState) -> str:
    return CONFIRM if state.get("proposals") else END


__all__ = [
    "CONFIRM", "EXPIRED", "NOT_PENDING", "PARK", "UNAVAILABLE",
    "after_confirm", "after_park", "confirm_records_node", "park_records_node",
]
