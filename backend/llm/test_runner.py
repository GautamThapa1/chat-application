"""The runner's own generator handling."""

import asyncio
from types import SimpleNamespace

from google.genai import types

from backend.llm.runner import run_turn_async
from backend.llm.testing import FakeChatData
from backend.llm.turn_control import TurnControl


class _HangingModels:
    """Streams one chunk, then waits forever; records when its stream closes."""

    def __init__(self):
        self.closed = asyncio.Event()

    async def count_tokens(self, *, model, contents):
        return SimpleNamespace(total_tokens=1)

    async def generate_content_stream(self, *, model, contents, config):
        closed = self.closed

        async def stream():
            try:
                yield SimpleNamespace(candidates=[SimpleNamespace(
                    content=types.Content(role="model", parts=[types.Part(text="Hi")]),
                    finish_reason=None)], text="Hi")
                await asyncio.Event().wait()
            finally:
                closed.set()

        return stream()


def test_closing_a_turn_at_a_yield_closes_the_model_stream_now():
    async def scenario():
        models = _HangingModels()
        turn = run_turn_async(
            "Hello", None, SimpleNamespace(models=models), "test-model", [], 7, "r1",
            control=TurnControl(), data=FakeChatData(),
        )
        assert (await anext(turn))[0] == "chunk"
        await turn.aclose()
        # Closed now, in this loop: not left to garbage collection.
        assert models.closed.is_set()

    asyncio.run(scenario())
