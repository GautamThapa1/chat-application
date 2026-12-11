"""Authenticate every gRPC call using session-token metadata (default deny)."""

import asyncio
import contextlib
import logging
from contextvars import ContextVar

import grpc

from backend.service import db
from shared_common.common.log import trace_context

# Must match the key the orchestrator sends (backend/orchestrator/grpc_session.py).
SESSION_METADATA_KEY = "session-token"
TRACE_METADATA_KEY = "x-trace-id"
logger = logging.getLogger(__name__)

# RPCs callable without a session. Anything NOT listed here requires one, so a
# new RPC added later is protected automatically.
PUBLIC_METHODS = frozenset({
    "/chat.ChatService/Register",
    "/chat.ChatService/Login",
    "/chat.ChatService/Logout",
    "/chat.ChatService/ValidateSession",
})

_current_user: ContextVar[int | None] = ContextVar("current_user", default=None)


def current_user_id() -> int:
    """The authenticated user for the RPC being handled (task or its threads)."""
    user_id = _current_user.get()
    if user_id is None:
        raise RuntimeError("current_user_id() called outside an authenticated RPC")
    return user_id


def _deny_handler(code: grpc.StatusCode, message: str):
    async def deny(request, context):
        await context.abort(code, message)

    return grpc.unary_unary_rpc_method_handler(deny)


async def _authenticate(context) -> int:
    """The caller's user id from the session metadata, or abort the RPC."""
    metadata = dict(context.invocation_metadata() or ())
    token = metadata.get(SESSION_METADATA_KEY, "")
    user_id = await asyncio.to_thread(db.get_session_user, token)
    if user_id is None:
        await context.abort(
            grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid session."
        )
    return user_id


def _trace_id(context) -> str:
    return dict(context.invocation_metadata() or ()).get(TRACE_METADATA_KEY) or "-"


async def _logged(name: str, call):
    """Run a handler, logging an unexpected failure with its traceback.

    A deliberate refusal (context.abort) is not a failure. The trace id is
    already set, so the line matches the web app's line for this request."""
    try:
        return await call()
    except grpc.aio.AbortError:
        raise
    except Exception:
        logger.exception("RPC %s failed", name)
        raise


class AuthInterceptor(grpc.aio.ServerInterceptor):
    async def intercept_service(self, continuation, handler_call_details):
        handler = await continuation(handler_call_details)
        name = handler_call_details.method.rsplit("/", 1)[-1]

        if handler is None:
            return handler

        if handler_call_details.method in PUBLIC_METHODS:
            if not handler.unary_unary:
                return handler
            public = handler.unary_unary

            async def traced(request, context):
                with trace_context(_trace_id(context)):
                    return await _logged(name, lambda: public(request, context))

            return grpc.unary_unary_rpc_method_handler(
                traced,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        if handler.response_streaming and not handler.request_streaming:
            inner_stream = handler.unary_stream

            async def authenticated_stream(request, context):
                # The ContextVars are set inside this generator, which gRPC
                # runs in one task, so they hold for the whole stream and
                # flow into asyncio.to_thread work.
                with trace_context(_trace_id(context)):
                    user_id = await _authenticate(context)
                    reset = _current_user.set(user_id)
                    try:
                        # aclosing: closing this stream closes the handler now,
                        # in this context, not later at garbage collection.
                        async with contextlib.aclosing(
                            inner_stream(request, context)
                        ) as responses:
                            async for response in responses:
                                yield response
                    finally:
                        _current_user.reset(reset)

            return grpc.unary_stream_rpc_method_handler(
                authenticated_stream,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        if handler.request_streaming or handler.response_streaming:
            # Fail closed: refuse what we have not taught the interceptor yet.
            return _deny_handler(
                grpc.StatusCode.UNIMPLEMENTED,
                "Streaming RPCs are not supported by the auth interceptor yet.",
            )

        inner = handler.unary_unary

        async def authenticated(request, context):
            with trace_context(_trace_id(context)):
                user_id = await _authenticate(context)
                reset = _current_user.set(user_id)
                try:
                    return await _logged(name, lambda: inner(request, context))
                finally:
                    _current_user.reset(reset)

        return grpc.unary_unary_rpc_method_handler(
            authenticated,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )
