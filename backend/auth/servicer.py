"""AuthService: sign-in, sessions and timezones (auth.proto)."""

from __future__ import annotations

import asyncio
import logging

import grpc

from backend.auth import store
from backend.generated import auth_pb2, auth_pb2_grpc

logger = logging.getLogger(__name__)

PUBLIC_METHODS = frozenset({
    "/auth.AuthService/Register",
    "/auth.AuthService/Login",
    "/auth.AuthService/Logout",
    "/auth.AuthService/ValidateSession",
})
# These need the internal token, no user id.
TOKEN_ONLY_METHODS = frozenset({
    "/auth.AuthService/ListUsers",
    "/auth.AuthService/AuthenticateSession",
    "/auth.AuthService/SetUserTimezone",
    "/auth.AuthService/ChangePassword",
    "/auth.AuthService/ResetPassword",
})


async def _abort_invalid(context, exc: ValueError) -> None:
    """Reject bad input, showing only messages written for the user."""
    if isinstance(exc, store.InvalidInput):
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
    logger.warning("Rejected a request: %s", type(exc).__name__)
    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid request.")


def _login(username: str, password: str) -> tuple[int | None, str | None]:
    user_id = store.authenticate(username, password)
    if user_id is None:
        return None, None
    return user_id, store.create_session(user_id)


class AuthServicer(auth_pb2_grpc.AuthServiceServicer):
    async def Register(self, request, context):
        try:
            user_id = await asyncio.to_thread(
                store.register_user, request.username, request.password)
        except store.UsernameTaken as exc:  # must come first: it is a ValueError too
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(exc))
        except ValueError as exc:
            await _abort_invalid(context, exc)
        logger.info("User registered user_id=%d", user_id)  # never the username
        return auth_pb2.RegisterResponse(user_id=user_id)

    async def Login(self, request, context):
        user_id, token = await asyncio.to_thread(_login, request.username, request.password)
        if user_id is None:
            logger.info("Login refused")  # never the username
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Invalid username or password.")
        logger.info("Login user_id=%d", user_id)
        return auth_pb2.LoginResponse(session_token=token, user_id=user_id)

    async def Logout(self, request, context):
        await asyncio.to_thread(store.delete_session, request.session_token)
        return auth_pb2.LogoutResponse()

    async def ValidateSession(self, request, context):
        identity = await asyncio.to_thread(store.get_session_identity, request.session_token)
        user_id, username = identity or (0, "")
        return auth_pb2.ValidateSessionResponse(
            valid=identity is not None, user_id=user_id, username=username)

    async def AuthenticateSession(self, request, context):
        user_id = await asyncio.to_thread(store.get_session_user, request.session_token)
        if user_id is None:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid session.")
        timezone = await asyncio.to_thread(store.get_user_timezone, user_id)
        return auth_pb2.AuthenticatedUser(user_id=user_id, timezone=timezone)

    async def ListUsers(self, request, context):
        users = await asyncio.to_thread(store.list_users)
        return auth_pb2.ListUsersResponse(users=[auth_pb2.UserSummary(**u) for u in users])

    async def SetUserTimezone(self, request, context):
        try:
            if not await asyncio.to_thread(
                store.set_user_timezone, request.user_id, request.timezone
            ):
                await context.abort(grpc.StatusCode.NOT_FOUND, "User not found.")
        except ValueError as exc:
            await _abort_invalid(context, exc)
        return auth_pb2.SetUserTimezoneResponse()

    async def ChangePassword(self, request, context):
        try:
            changed = await asyncio.to_thread(
                store.change_password, request.session_token,
                request.current_password, request.new_password)
        except ValueError as exc:
            await _abort_invalid(context, exc)
        if not changed:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid session.")
        logger.info("Password changed")
        return auth_pb2.ChangePasswordResponse()

    async def ResetPassword(self, request, context):
        temporary = await asyncio.to_thread(store.reset_password, request.user_id)
        if temporary is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, "User not found.")
        logger.info("Password reset user_id=%d", request.user_id)
        return auth_pb2.ResetPasswordResponse(temporary_password=temporary)
