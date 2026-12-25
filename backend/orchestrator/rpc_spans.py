"""Makes every call to a service a step of the trace being recorded, with the
service's own steps under it. With no recording open a call passes untouched."""

from __future__ import annotations

import logging
from typing import NamedTuple

import grpc

from shared_common.common import spans
from shared_common.common.spans import STEPS_KEY

logger = logging.getLogger(__name__)


class _Details(NamedTuple):
    """The call's details, as both kinds of channel read them."""
    method: str
    timeout: float | None
    metadata: object
    credentials: object
    wait_for_ready: bool | None
    compression: object = None


def _name(method: str | bytes) -> str:
    """"/chat.ChatService/SaveTurn" as "chat.SaveTurn"."""
    path = method.decode() if isinstance(method, bytes) else method
    service, _, call = path.strip("/").rpartition("/")
    return f"{service.partition('.')[0]}.{call}"


def _asking(details, metadata) -> _Details:
    return _Details(details.method, details.timeout, metadata, details.credentials,
                    details.wait_for_ready, getattr(details, "compression", None))


def _finish(span, code, trailing) -> None:
    span.finish(ok=code == grpc.StatusCode.OK)
    try:
        steps = next((value for key, value in trailing or () if key == STEPS_KEY), "")
        if isinstance(steps, str):
            spans.attach(span, steps)
    except Exception as exc:  # the answer matters more than its timing
        logger.warning("Could not read a service's steps: %s", type(exc).__name__)


class AsyncSpans(grpc.aio.UnaryUnaryClientInterceptor):
    async def intercept_unary_unary(self, continuation, client_call_details, request):
        if spans.current() is None:
            return await continuation(client_call_details, request)
        span = spans.begin(_name(client_call_details.method), "rpc")
        call = None
        try:
            call = await continuation(_asking(client_call_details, grpc.aio.Metadata(
                *(client_call_details.metadata or ()), (STEPS_KEY, "1"))), request)
            _finish(span, await call.code(), await call.trailing_metadata())
            return call
        except BaseException:
            if call is not None:
                call.cancel()  # the caller gave up while we waited for it here
            raise
        finally:
            span.finish(ok=False)


class SyncSpans(grpc.UnaryUnaryClientInterceptor):
    def intercept_unary_unary(self, continuation, client_call_details, request):
        if spans.current() is None:
            return continuation(client_call_details, request)
        span = spans.begin(_name(client_call_details.method), "rpc")
        try:
            call = continuation(_asking(client_call_details, (
                *(client_call_details.metadata or ()), (STEPS_KEY, "1"))), request)
            _finish(span, call.code(), call.trailing_metadata())
            return call
        finally:
            span.finish(ok=False)
