"""Test helpers for driving the async gRPC service from synchronous tests."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any


def iterate_async(make: Callable[[], AsyncIterator[Any]]) -> Iterator[Any]:
    """Step an async iterator one item per ``next()``, on a private loop.

    Every step runs in the same ``contextvars`` context, as gRPC runs a
    streaming handler in one task, so ContextVars set by the interceptor hold
    across steps. Exceptions from the iterator surface from ``next()``.
    """
    loop = asyncio.new_event_loop()
    context = contextvars.copy_context()

    def run(coro):
        return loop.run_until_complete(loop.create_task(coro, context=context))

    async def start():
        return make()

    stream = run(start())
    try:
        while True:
            try:
                item = run(stream.__anext__())
            except StopAsyncIteration:
                return
            yield item
    finally:
        try:
            run(stream.aclose())
        finally:
            loop.close()


def call_async(coro_fn: Callable[..., Any], *args: Any) -> Any:
    """Run one async handler call to completion (for unary RPC tests)."""
    return asyncio.run(coro_fn(*args))


class ThreadedServer:
    """Runs a ``grpc.aio`` server on its own event loop thread."""

    def __init__(self, make_server: Callable[[], Any]) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self.server = self.run(self._create(make_server))

    async def _create(self, make_server):
        server = make_server()
        await server.start()
        return server

    def run(self, coro, timeout: float = 10) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def stop(self) -> None:
        try:
            self.run(self.server.stop(grace=None))
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)
            self._loop.close()


def internal_metadata(user_id, timezone: str = "UTC") -> tuple:
    """The metadata the orchestrator sends a service for `user_id` (tests)."""
    import os

    return (("x-internal-token", os.environ["INTERNAL_SERVICE_TOKEN"]),
            ("x-user-id", str(user_id)), ("x-user-tz", timezone))


def make_user(username: str = "user", password: str = "", timezone: str = "UTC") -> int:
    """A user row in chat's local list (tests): auth owns real accounts.

    `password` is accepted for the old register_user call shape and ignored.
    """
    from backend.chat import db

    conn = db.get_connection()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, timezone) VALUES (?, '', ?)",
                (username, timezone),
            )
        return cur.lastrowid
    finally:
        conn.close()
