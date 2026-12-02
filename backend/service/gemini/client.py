"""Helpers around the Google GenAI client (sync for tools, async for the graph).

The client is still created by ``backend.service.main`` and injected into
ChatServicer. This module deliberately does not create a second client.
"""

from __future__ import annotations

from typing import Any

from google.genai import types

from backend.service.gemini_chat import bounded_contents_async


async def build_initial_contents_async(
    message: str,
    gemini_aio: Any,
    model: str,
    history: list[dict[str, str]],
    images: list[dict] | None = None,
) -> list[types.Content]:
    """Token-bounded history selection for a graph run (async client)."""
    return await bounded_contents_async(message, gemini_aio, model, history, images)


__all__ = ["build_initial_contents_async"]
