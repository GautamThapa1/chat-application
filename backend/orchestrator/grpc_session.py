"""Call a service as the signed-in user.

The web app never forwards a session token to a service. Each call first asks
the auth service whose session it is (``AuthenticateSession``, which counts as
activity and moves the session's idle end), then calls the service with the
internal token and that user's id and timezone (see backend/internal_auth.py).
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

from backend.generated import auth_pb2
from shared_common.common.log import get_trace_id

TRACE_METADATA_KEY = "x-trace-id"
# Server-streaming RPCs: the call object is read with `async for` and cancelled.
STREAMING = frozenset({"StreamMessage"})


def trace_metadata() -> tuple:
    """The current trace id as gRPC metadata, for calls made without a user."""
    trace_id = get_trace_id()
    return ((TRACE_METADATA_KEY, trace_id),) if trace_id != "-" else ()


def internal_metadata(user_id: int | None = None, timezone: str = "UTC") -> tuple:
    """The internal token (and, for a user call, the user) for a service call."""
    token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
    if not token:
        raise RuntimeError("Set INTERNAL_SERVICE_TOKEN: services trust only that token.")
    user = () if user_id is None else (("x-user-id", str(user_id)), ("x-user-tz", timezone))
    return (("x-internal-token", token), *user, *trace_metadata())


@dataclass(frozen=True)
class Identity:
    user_id: int
    timezone: str


AUTH_TIMEOUT_SECONDS = 5


async def authenticate(auth_stub, session_token: str,
                       timeout: float | None = None) -> Identity:
    """Who holds this session (raises the auth service's gRPC error otherwise).

    Always with a deadline: a hung auth must not stall Stop or a save."""
    found = await auth_stub.AuthenticateSession(
        auth_pb2.AuthenticateSessionRequest(session_token=session_token),
        metadata=internal_metadata(),
        timeout=timeout or AUTH_TIMEOUT_SECONDS,
    )
    return Identity(user_id=found.user_id, timezone=found.timezone or "UTC")


class _Stream:
    """A server-streaming call that authenticates when it is first read."""

    def __init__(self, session: "SessionStub", rpc, request, kwargs):
        self._session, self._rpc, self._request, self._kwargs = session, rpc, request, kwargs
        self._call = None
        self._cancelled = False

    async def __aiter__(self):
        identity = await self._session.identity()
        if self._cancelled:
            return
        self._call = self._rpc(
            self._request,
            metadata=internal_metadata(identity.user_id, identity.timezone),
            **self._kwargs,
        )
        async for event in self._call:
            yield event

    def cancel(self) -> bool:
        self._cancelled = True
        return self._call.cancel() if self._call is not None else True


class _TurnStream:
    """A turn run here by the TurnRunner, as the session's user, started when
    first read (like _Stream). A Stop cancels the task reading it, which
    reaches the running turn directly."""

    def __init__(self, session: "SessionStub", runner, request):
        self._session, self._runner, self._request = session, runner, request
        self._cancelled = False

    async def __aiter__(self):
        with self._runner.trace(self._request):  # from the session check on
            identity = await self._session.identity()
            if self._cancelled:
                return
            # aclosing: closing this stream closes the turn too, so its cleanup
            # (a claimed Stop's save) runs then, not at garbage collection.
            async with contextlib.aclosing(
                    self._runner.stream(self._request, identity)) as events:
                async for event in events:
                    yield event

    def cancel(self) -> bool:
        self._cancelled = True
        return True


class SessionStub:
    """A service stub whose every call is made as the session's user.

    `state` holds ``grpc_stub`` (the service) and ``auth_stub`` (the auth
    service); `token` is the user's session token from the cookie.
    """

    def __init__(self, state, token: str):
        self.stub = state.grpc_stub
        self._auth = state.auth_stub
        self._token = token
        self._turns = getattr(state, "turn_runner", None)

    async def identity(self, timeout: float | None = None) -> Identity:
        return await authenticate(self._auth, self._token, timeout)

    def __getattr__(self, name):
        if name == "StreamMessage" and self._turns is not None:
            return lambda request, **kwargs: _TurnStream(self, self._turns, request)
        rpc = getattr(self.stub, name)
        if name in STREAMING:
            return lambda request, **kwargs: _Stream(self, rpc, request, kwargs)

        async def call(request, **kwargs):
            identity = await self.identity(kwargs.get("timeout"))
            return await rpc(
                request,
                metadata=internal_metadata(identity.user_id, identity.timezone),
                **kwargs,
            )

        return call
