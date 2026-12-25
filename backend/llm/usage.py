"""Count a turn's model calls and tokens, for its summary log line.

`metered(aio, usage)` wraps the async client (``client.aio``) a turn uses:
every ``models.generate_content_stream`` call is counted, and the last
``usage_metadata`` each stream reports is added to the totals. Everything
else (``count_tokens``) passes through untouched. Only numbers are kept.
Each call is also a step of the trace being recorded, if one is (spans.py).
"""

import time
from dataclasses import dataclass, field
from typing import Any

from shared_common.common import spans


@dataclass
class TurnUsage:
    model_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    # The step of the newest model call: flow.py adds which agent made it.
    last_call: Any = field(default=None, repr=False, compare=False)

    def add(self, metadata: Any) -> None:
        self.tokens_in += getattr(metadata, "prompt_token_count", None) or 0
        # Gemini reports what the model thought apart from what it wrote; both are output.
        self.tokens_out += getattr(metadata, "candidates_token_count", None) or 0
        self.tokens_out += getattr(metadata, "thoughts_token_count", None) or 0


class _Models:
    def __init__(self, models: Any, usage: TurnUsage):
        self._models = models
        self._usage = usage

    async def generate_content_stream(self, **kwargs: Any):
        self._usage.model_calls += 1
        # `begin`: a generator must not change the context of whoever reads it.
        call = self._usage.last_call = spans.begin(
            "model_call", "generation", model=kwargs.get("model"))
        started = time.monotonic()
        try:
            stream = await self._models.generate_content_stream(**kwargs)
        except BaseException:
            call.finish(ok=False)
            raise
        return _counted(stream, self._usage, call, started)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._models, name)


async def _counted(stream: Any, usage: TurnUsage, call: Any, started: float):
    # A stream's usage grows as it goes: the last report holds the totals.
    last, waiting, ok = None, True, False
    try:
        async for chunk in stream:
            if waiting:
                waiting = False
                call.set(first_ms=round((time.monotonic() - started) * 1000))
            metadata = getattr(chunk, "usage_metadata", None)
            if metadata is not None:
                last = metadata
            yield chunk
        ok = True
    finally:
        if last is not None:
            before = usage.tokens_in, usage.tokens_out
            usage.add(last)
            call.set(tokens_in=usage.tokens_in - before[0], tokens_out=usage.tokens_out - before[1])
        call.finish(ok)


class _Metered:
    def __init__(self, aio: Any, usage: TurnUsage):
        self._aio = aio
        self.usage = usage  # read by flow.py for each call's own tokens
        self.models = _Models(aio.models, usage)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._aio, name)


def metered(aio: Any, usage: TurnUsage) -> Any:
    """`aio` with every model call counted into `usage`."""
    return _Metered(aio, usage) if aio is not None else None
