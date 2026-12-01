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
        self._read: asyncio.Future | None = None

    def __aiter__(self) -> "_AsyncStream":
        return self

    async def __anext__(self) -> Any:
        # A fake read may block (tests hold it open), so it runs in a thread
        # and the event loop stays free, like a real network read.
        self._read = asyncio.ensure_future(
            asyncio.to_thread(next, self._iterator, _DONE)
        )
        item = await asyncio.shield(self._read)
        if item is _DONE:
            raise StopAsyncIteration
        return item

    def _close_source(self, *_: Any) -> None:
        close = getattr(self._source, "close", None)
        if callable(close):
            close()

    async def aclose(self) -> None:
        # A cancelled read keeps running in its thread; the source closes when
        # it returns, as an aborted network read would end the response.
        if self._read is not None and not self._read.done():
            self._read.add_done_callback(self._close_source)
        else:
            self._close_source()


class AsyncModelsAdapter:
    def __init__(self, sync_models: Any) -> None:
        self._models = sync_models

    async def generate_content_stream(self, **kwargs: Any) -> _AsyncStream:
        return _AsyncStream(self._models.generate_content_stream(**kwargs))

    async def count_tokens(self, **kwargs: Any) -> Any:
        return self._models.count_tokens(**kwargs)


def as_async_client(sync_client: Any) -> SimpleNamespace:
    return SimpleNamespace(models=AsyncModelsAdapter(sync_client.models))


def collect_turn(message, sync_client, model, history, user_id, request_id, **kwargs):
    """Run ``run_turn_async`` with a sync fake to completion; return its events.

    For sync tests only: it starts its own event loop.
    """
    from backend.service.gemini.runner import run_turn_async

    async def collect():
        return [
            event
            async for event in run_turn_async(
                message, sync_client, as_async_client(sync_client), model,
                history, user_id, request_id, **kwargs,
            )
        ]

    return asyncio.run(collect())


__all__ = ["AsyncModelsAdapter", "as_async_client", "collect_turn"]
