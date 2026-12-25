"""Services trust only the orchestrator: its internal token and the identity it sends.

The orchestrator checks the user's session with the auth service once per request,
then calls a service with three metadata keys: ``x-internal-token`` (the shared
INTERNAL_SERVICE_TOKEN), ``x-user-id`` and ``x-user-tz``. A service never sees a
session token. Every method is default-deny and needs the token and a user id,
except the ones the service lists as public (no token) or token-only (no user).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import logging
import os
from contextvars import ContextVar
from typing import Callable

import grpc

from shared_common.common import spans
from shared_common.common.log import trace_context

logger = logging.getLogger(__name__)

TOKEN_KEY = "x-internal-token"
USER_ID_KEY = "x-user-id"
USER_TZ_KEY = "x-user-tz"
TRACE_KEY = "x-trace-id"
# "1" in a call asks how long the steps of its handler took; the answer comes
# back under the same key, in the reply's trailing metadata (spans.encode).
STEPS_KEY = "x-steps"

_current_user: ContextVar[int | None] = ContextVar("internal_user", default=None)
_current_timezone: ContextVar[str] = ContextVar("internal_timezone", default="UTC")


def current_user_id() -> int:
    """The user the orchestrator sent for the RPC being handled."""
    user_id = _current_user.get()
    if user_id is None:
        raise RuntimeError("current_user_id() called outside a user RPC")
    return user_id


def current_timezone() -> str:
    """That user's timezone, as the orchestrator sent it ("UTC" if none)."""
    return _current_timezone.get()


def _deny_handler(code: grpc.StatusCode, message: str):
    async def deny(request, context):
        await context.abort(code, message)

    return grpc.unary_unary_rpc_method_handler(deny)


async def _logged(name: str, call):
    """Run a handler, logging an unexpected failure with its traceback."""
    try:
        return await call()
    except grpc.aio.AbortError:
        raise
    except Exception:
        logger.exception("RPC %s failed", name)
        raise


async def _measured(name: str, context, call):
    """Run a handler, answering with its steps if the caller asked for them. A
    call that fails says nothing about its steps."""
    if dict(context.invocation_metadata() or ()).get(STEPS_KEY) != "1":
        return await call()
    with spans.recording(name) as recorded:
        response = await call()
    try:
        context.set_trailing_metadata(((STEPS_KEY, spans.encode(recorded)),))
    except Exception as exc:  # the answer matters more than its timing
        logger.warning("Could not send the steps of %s (%s).", name, type(exc).__name__)
    return response


class InternalInterceptor(grpc.aio.ServerInterceptor):
    def __init__(
        self,
        public_methods: frozenset[str] = frozenset(),
        token_only_methods: frozenset[str] = frozenset(),
        internal_token: str | None = None,
        on_user: Callable[[int, str], object] | None = None,
    ) -> None:
        token = os.getenv("INTERNAL_SERVICE_TOKEN", "") if internal_token is None \
            else internal_token
        if not token:
            raise ValueError("Set INTERNAL_SERVICE_TOKEN: services trust only that token.")
        self._token = token.encode()
        self._public = public_methods
        self._token_only = token_only_methods
        self._on_user = on_user

    def _token_ok(self, metadata: dict) -> bool:
        return hmac.compare_digest(metadata.get(TOKEN_KEY, "").encode(), self._token)

    async def _identity(self, context, needs_user: bool):
        """(user id or None, timezone) from the metadata, or abort the RPC."""
        metadata = dict(context.invocation_metadata() or ())
        if not self._token_ok(metadata):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Not an internal call.")
        if not needs_user:
            return None, "UTC"
        try:
            user_id = int(metadata.get(USER_ID_KEY, ""))
        except ValueError:
            user_id = 0
        if user_id < 1:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing user.")
        timezone = metadata.get(USER_TZ_KEY) or "UTC"
        if self._on_user is not None:
            result = await asyncio.to_thread(self._on_user, user_id, timezone)
            if inspect.isawaitable(result):
                await result
        return user_id, timezone

    async def intercept_service(self, continuation, handler_call_details):
        handler = await continuation(handler_call_details)
        if handler is None:
            return handler
        method = handler_call_details.method
        name = method.rsplit("/", 1)[-1]

        def trace(context) -> str:
            return dict(context.invocation_metadata() or ()).get(TRACE_KEY) or "-"

        if method in self._public:
            if not handler.unary_unary:
                return handler
            public = handler.unary_unary

            async def traced(request, context):
                with trace_context(trace(context)):
                    return await _measured(name, context, lambda: _logged(
                        name, lambda: public(request, context)))

            return grpc.unary_unary_rpc_method_handler(
                traced,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        needs_user = method not in self._token_only

        if handler.response_streaming and not handler.request_streaming:
            inner_stream = handler.unary_stream

            async def checked_stream(request, context):
                # The ContextVars are set inside this generator, which gRPC runs
                # in one task, so they hold for the whole stream.
                with trace_context(trace(context)):
                    user_id, timezone = await self._identity(context, needs_user)
                    user = _current_user.set(user_id)
                    zone = _current_timezone.set(timezone)
                    try:
                        # aclosing: closing this stream closes the handler now.
                        async with contextlib.aclosing(
                            inner_stream(request, context)
                        ) as responses:
                            async for response in responses:
                                yield response
                    finally:
                        with contextlib.suppress(ValueError):
                            _current_timezone.reset(zone)
                            _current_user.reset(user)

            return grpc.unary_stream_rpc_method_handler(
                checked_stream,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        if handler.request_streaming or handler.response_streaming:
            return _deny_handler(  # fail closed on what is not taught here yet
                grpc.StatusCode.UNIMPLEMENTED, "Streaming requests are not supported.")

        inner = handler.unary_unary

        async def identified(request, context):
            user_id, timezone = await self._identity(context, needs_user)
            user = _current_user.set(user_id)
            zone = _current_timezone.set(timezone)
            try:
                return await _logged(name, lambda: inner(request, context))
            finally:
                _current_timezone.reset(zone)
                _current_user.reset(user)

        async def checked(request, context):
            with trace_context(trace(context)):
                return await _measured(name, context, lambda: identified(request, context))

        return grpc.unary_unary_rpc_method_handler(
            checked,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )


__all__ = [
    "InternalInterceptor", "STEPS_KEY", "TOKEN_KEY", "TRACE_KEY", "USER_ID_KEY", "USER_TZ_KEY",
    "current_timezone", "current_user_id",
]
