import hmac
import ipaddress
import math
import os
import time

from limits import parse
from limits.storage import MemoryStorage
from limits.strategies import FixedWindowRateLimiter, MovingWindowRateLimiter
from slowapi import Limiter
from starlette.requests import Request

# Sent by the frontend host's proxy, together with the visitor's address.
PROXY_SECRET_HEADER = "x-proxy-secret"
MIN_PROXY_SECRET_LENGTH = 32


def client_address(request: Request) -> str:
    """The address per-client limits count.

    Headers are believed only as configured:
    1. With the PROXY_SHARED_SECRET value, our own proxy is calling, and the
       first X-Forwarded-For entry is the visitor it saw.
    2. Otherwise the TRUSTED_CLIENT_IP_HEADER header, one the host's edge
       sets itself (cf-connecting-ip behind Cloudflare).
    3. Otherwise the address of the connection.
    """
    secret = os.getenv("PROXY_SHARED_SECRET", "")
    if len(secret) >= MIN_PROXY_SECRET_LENGTH and hmac.compare_digest(
        request.headers.get(PROXY_SECRET_HEADER, "").encode("latin-1"),
        secret.encode("utf-8"),
    ):
        visitor = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        try:
            return str(ipaddress.ip_address(visitor))
        except ValueError:
            pass
    trusted = os.getenv("TRUSTED_CLIENT_IP_HEADER", "")
    if trusted and request.headers.get(trusted):
        return request.headers[trusted]
    return request.client.host if request.client else "unknown"


limiter = Limiter(key_func=client_address)

storage = MemoryStorage()
strategy = FixedWindowRateLimiter(storage)
# Per address, for API calls only. Opening a page makes about 10 of them and a
# reply 3, and people who share a connection share the address.
DEFAULT_LIMIT = parse("240/minute")


def default_limit_retry_after(client_id: str) -> int | None:
    """None if allowed, else seconds until the client may retry."""
    if strategy.hit(DEFAULT_LIMIT, "default", client_id):
        return None
    stats = strategy.get_window_stats(DEFAULT_LIMIT, "default", client_id)
    return max(1, math.ceil(stats.reset_time - time.time()))

moving_strategy = MovingWindowRateLimiter(storage)
MESSAGE_LIMIT = parse("10/minute")


def message_limit_retry_after(user_id: int) -> int | None:
    """None if this user may send a chat message, else seconds to wait."""
    key = str(user_id)
    if moving_strategy.hit(MESSAGE_LIMIT, "ws-message", key):
        return None
    stats = moving_strategy.get_window_stats(MESSAGE_LIMIT, "ws-message", key)
    return max(1, math.ceil(stats.reset_time - time.time()))

# Per account, so it holds across many client addresses. The cost: someone
# who keeps guessing can also lock the real owner out until the window passes.
LOGIN_LIMIT = parse("10/15 minutes")


def login_limit_retry_after(username: str) -> int | None:
    """Count one login attempt; None if allowed, else seconds to wait."""
    key = username.lower()  # usernames ignore case
    if moving_strategy.hit(LOGIN_LIMIT, "login-user", key):
        return None
    stats = moving_strategy.get_window_stats(LOGIN_LIMIT, "login-user", key)
    return max(1, math.ceil(stats.reset_time - time.time()))


def clear_login_limit(username: str) -> None:
    """A correct password starts the count again."""
    moving_strategy.clear(LOGIN_LIMIT, "login-user", username.lower())


def reset_limits() -> None:
    """Clear all counters. Used by tests."""
    limiter.reset()
    storage.reset()