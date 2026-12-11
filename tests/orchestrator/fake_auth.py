"""An AuthService stand-in for the web app's tests."""

from __future__ import annotations

import grpc

from backend.generated import auth_pb2


def rpc_error(code: grpc.StatusCode, details: str) -> grpc.aio.AioRpcError:
    return grpc.aio.AioRpcError(code, grpc.aio.Metadata(), grpc.aio.Metadata(), details=details)


class FakeAuth:
    """Any non-empty session token is `user_id` in `timezone`.

    Counts AuthenticateSession (activity) and ValidateSession (a bare check)
    calls; `unavailable` makes both fail as if auth were down.
    """

    def __init__(self, user_id: int = 1, timezone: str = "UTC", username: str = "tester"):
        self.user_id = user_id
        self.timezone = timezone
        self.username = username
        self.unavailable = False
        self.authenticated: list[str] = []
        self.validated: list[str] = []
        self.timezones: list[tuple[int, str]] = []

    def _check(self):
        if self.unavailable:
            raise rpc_error(grpc.StatusCode.UNAVAILABLE, "auth is down")

    async def AuthenticateSession(self, request, metadata=None, timeout=None, **kwargs):
        self._check()
        self.authenticated.append(request.session_token)
        if not request.session_token:
            raise rpc_error(grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid session.")
        return auth_pb2.AuthenticatedUser(user_id=self.user_id, timezone=self.timezone)

    async def ValidateSession(self, request, metadata=None, **kwargs):
        self._check()
        self.validated.append(request.session_token)
        valid = bool(request.session_token)
        return auth_pb2.ValidateSessionResponse(
            valid=valid, user_id=self.user_id if valid else 0,
            username=self.username if valid else "")

    async def SetUserTimezone(self, request, metadata=None, **kwargs):
        self._check()
        self.timezones.append((request.user_id, request.timezone))
        return auth_pb2.SetUserTimezoneResponse()


# What a service call carries for FakeAuth's default user (conftest sets the token).
USER_METADATA = (
    ("x-internal-token", "test-internal-token"), ("x-user-id", "1"), ("x-user-tz", "UTC"),
)
