"""An async face for the synchronous fake Gemini clients used in tests.

``as_async_client(fake)`` returns an object shaped like ``client.aio``:
``await aio.models.generate_content_stream(...)`` gives an async iterator
over the fake's (sync) stream, and ``await aio.models.count_tokens(...)``
calls the fake's ``count_tokens``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any


_DONE = object()


class _AsyncStream:
    def __init__(self, iterable: Any) -> None:
        self._source = iterable
        self._iterator = iter(iterable)

    def __aiter__(self) -> "_AsyncStream":
        return self

    async def __anext__(self) -> Any:
        # A fake read may block (tests hold it open), so it runs in a thread
        # and the event loop stays free, like a real network read.
        item = await asyncio.to_thread(next, self._iterator, _DONE)
        if item is _DONE:
            raise StopAsyncIteration
        return item

    async def aclose(self) -> None:
        close = getattr(self._source, "close", None)
        if callable(close):
            close()


class AsyncModelsAdapter:
    def __init__(self, sync_models: Any) -> None:
        self._models = sync_models

    async def generate_content_stream(self, **kwargs: Any) -> _AsyncStream:
        return _AsyncStream(self._models.generate_content_stream(**kwargs))

    async def count_tokens(self, **kwargs: Any) -> Any:
        return self._models.count_tokens(**kwargs)


def as_async_client(sync_client: Any) -> SimpleNamespace:
    return SimpleNamespace(models=AsyncModelsAdapter(sync_client.models))


__all__ = ["AsyncModelsAdapter", "as_async_client"]
