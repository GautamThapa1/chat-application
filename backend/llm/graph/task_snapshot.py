"""The tasks specialist reads the user's tasks as they are now, before its
first call: earlier replies in the history may be out of date.

The snapshot is the `list_tasks` result, shown to the model as a call it
made and its response, placed just before the user's message. It lives on
the turn's TurnControl only, never in contents, history or a checkpoint.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

from google.genai import types

from backend.llm import flow, gemini_chat

UNAVAILABLE = {"error": "Could not load your tasks right now."}
# Gemini 3 asks for a thought signature on a function call it did not make.
_SKIP_SIGNATURE = b"skip_thought_signature_validator"


def fetch(user_id: int, control) -> dict:
    """{"current_tasks", "fetched_at"} or the error; its ids count as listed."""
    started = time.monotonic()
    try:
        result = gemini_chat.dispatch_tool_call(
            "list_tasks", {}, user_id, user_message="", history=[],
            confirmation_token="", control=control).response
        snapshot = {"current_tasks": result["tasks"],
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    except Exception:
        snapshot = dict(UNAVAILABLE)
    flow.tool_step("list_tasks", "error" if "error" in snapshot else "ok",
                   int((time.monotonic() - started) * 1000))
    return snapshot


def contents_with(snapshot: dict) -> list[types.Content]:
    return [
        types.Content(role="model", parts=[types.Part(
            function_call=types.FunctionCall(name="list_tasks", args={}),
            thought_signature=_SKIP_SIGNATURE)]),
        types.Content(role="user", parts=[types.Part(
            function_response=types.FunctionResponse(name="list_tasks", response=snapshot))]),
    ]


def insert(contents: list, snapshot: dict, at: int) -> list:
    """A copy of `contents` with the snapshot before index `at` (the user's message)."""
    return [*contents[:at], *contents_with(snapshot), *contents[at:]]
