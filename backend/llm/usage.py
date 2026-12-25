"""Count a turn's model calls and tokens, for its summary log line.

`metered(aio, usage)` wraps the async client (``client.aio``) a turn uses:
every ``models.generate_content_stream`` call is counted, and the last
``usage_metadata`` each stream reports is added to the totals. Everything
else (``count_tokens``) passes through untouched. Only numbers are kept.
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class TurnUsage:
    model_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0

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
        stream = await self._models.generate_content_stream(**kwargs)
        return _counted(stream, self._usage)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._models, name)


async def _counted(stream: Any, usage: TurnUsage):
    # A stream's usage grows as it goes: the last report holds the totals.
    last = None
    try:
        async for chunk in stream:
            metadata = getattr(chunk, "usage_metadata", None)
            if metadata is not None:
                last = metadata
            yield chunk
    finally:
        if last is not None:
            usage.add(last)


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
