"""The auth service's data: users, password hashes, sessions and timezones.

Only this module runs SQL on the auth database. The rules are the ones chat used
before auth became a service: scrypt hashes, sessions stored as token hashes, a
15-minute idle limit moved by activity at most once a minute, a 7-day maximum.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import sqlcipher3

from backend import sqlcipher

DB_PATH = os.getenv("AUTH_DB_PATH", "auth.db")

# A session ends after this long without activity (AuthenticateSession)...
SESSION_TTL_SECONDS = 15 * 60
# ...and this long after login, however active it is. Keep in step with the
# web app's cookie lifetime (SESSION_MAX_AGE in backend/orchestrator/auth.py).
SESSION_MAX_LIFETIME_SECONDS = 7 * 24 * 3600
# Activity moves the end forward at most this often, to spare database writes.
SESSION_TOUCH_INTERVAL_SECONDS = 60


class InvalidInput(ValueError):
    """Bad input, with a message written for the user."""


class UsernameTaken(InvalidInput):
    pass


def get_connection():
    return sqlcipher.connect(DB_PATH)


def create_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            timezone      TEXT NOT NULL DEFAULT 'UTC',
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_seen     INTEGER NOT NULL DEFAULT 0
        )
    """)
    if "last_seen" not in {row[1] for row in conn.execute("PRAGMA table_info(users)")}:
        conn.execute("ALTER TABLE users ADD COLUMN last_seen INTEGER NOT NULL DEFAULT 0")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL
        )
    """)


def init_db() -> None:
    conn = get_connection()
    try:
        with conn:
            create_tables(conn)
            purge_expired_sessions(conn)
    finally:
        conn.close()


def purge_expired_sessions(conn) -> None:
    conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (int(time.time()),))


# --------------------------------------------------------------------------- #
# Passwords
# --------------------------------------------------------------------------- #
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1


def hash_password(password: str) -> str:
    """Salted, deliberately slow hash. Format: scrypt$n$r$p$salt$hash (hex)."""
    salt = os.urandom(16)  # unique per hash: same password -> different result
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt_hex, hash_hex = stored.split("$")
        digest = hashlib.scrypt(
            password.encode(),
            salt=bytes.fromhex(salt_hex),
            n=int(n), r=int(r), p=int(p),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, bytes.fromhex(hash_hex))  # constant-time


# --------------------------------------------------------------------------- #
# Users
# --------------------------------------------------------------------------- #
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,32}$")
_MIN_PASSWORD, _MAX_PASSWORD = 8, 128  # the max stops huge-password CPU abuse

# Burns the same CPU time when the username doesn't exist, so response timing
# can't be used to discover valid usernames.
_DUMMY_HASH = hash_password("dummy-password-for-timing")


def _check_password_length(password: str) -> None:
    if not _MIN_PASSWORD <= len(password) <= _MAX_PASSWORD:
        raise InvalidInput(
            f"Password must be {_MIN_PASSWORD}-{_MAX_PASSWORD} characters."
        )


def register_user(username: str, password: str) -> int:
    """Create a user and return its id. Raises InvalidInput / UsernameTaken."""
    if not _USERNAME_RE.match(username):
        raise InvalidInput("Username must be 3-32 chars: letters, digits, underscore.")
    _check_password_length(password)
    password_hash = hash_password(password)
    conn = get_connection()
    try:
        for _ in range(5):
            # A random id, never the next number: chat keeps data by user id, so
            # an id must never be handed out twice, even if this database loses
            # rows (a lost backup) or starts empty. Above old counter ids, and
            # below 2**53 so the browser's numbers stay exact.
            user_id = secrets.randbelow(2**53 - 2**31) + 2**31
            try:
                with conn:
                    conn.execute(
                        "INSERT INTO users (id, username, password_hash) VALUES (?, ?, ?)",
                        (user_id, username, password_hash),
                    )
                return user_id
            except sqlcipher3.IntegrityError as exc:
                if conn.execute("SELECT 1 FROM users WHERE username = ?",
                                (username,)).fetchone():
                    raise UsernameTaken("Username already taken.") from exc
        raise RuntimeError("Could not pick a free user id.")
    finally:
        conn.close()


def authenticate(username: str, password: str) -> int | None:
    """Return the user id if the credentials are right, else None."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id, password_hash FROM users WHERE username = ?", (username,)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        verify_password(password, _DUMMY_HASH)  # equalize timing
        return None
    return row["id"] if verify_password(password, row["password_hash"]) else None


def list_users() -> list[dict]:
    """Every account, for the admin page: never a password hash or a session."""
    conn = get_connection()
    try:
        return [dict(row) for row in conn.execute(
            "SELECT id AS user_id, username, "
            "CAST(strftime('%s', created_at) AS INTEGER) AS created_at, last_seen "
            "FROM users ORDER BY username")]
    finally:
        conn.close()


def get_user_timezone(user_id: int) -> str:
    conn = get_connection()
    try:
        row = conn.execute("SELECT timezone FROM users WHERE id = ?", (user_id,)).fetchone()
        return (row["timezone"] if row else None) or "UTC"
    finally:
        conn.close()


def set_user_timezone(user_id: int, timezone_name: str) -> bool:
    """Store a valid IANA timezone; False if there is no such user."""
    try:
        ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, TypeError, ValueError) as exc:
        raise InvalidInput("Timezone must be a valid IANA timezone.") from exc
    conn = get_connection()
    try:
        with conn:
            updated = conn.execute(
                "UPDATE users SET timezone = ? WHERE id = ?", (timezone_name, user_id)
            )
        return bool(updated.rowcount)
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
def _hash_token(token: str) -> str:
    """Store only a hash, so a leaked DB file does not leak usable sessions."""
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: int, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Create a session for a user. The raw token is returned ONCE."""
    token = secrets.token_urlsafe(32)  # 256 bits of randomness
    now = int(time.time())
    conn = get_connection()
    try:
        with conn:
            purge_expired_sessions(conn)
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at)"
                " VALUES (?, ?, ?, ?)",
                (_hash_token(token), user_id, now, now + ttl_seconds),
            )
            conn.execute("UPDATE users SET last_seen = ? WHERE id = ?", (now, user_id))
    finally:
        conn.close()
    return token


_LIVE_SESSION = "s.token_hash = ? AND s.expires_at > ? AND s.created_at > ?"


def _live_session_args(token: str, now: int) -> tuple:
    return (_hash_token(token), now, now - SESSION_MAX_LIFETIME_SECONDS)


def get_session_user(token: str) -> int | None:
    """The user_id for a live token, else None. This is activity: the session's
    idle limit starts again (at most once a minute, never past its lifetime)."""
    if not token:
        return None
    now = int(time.time())
    conn = get_connection()
    try:
        row = conn.execute(
            f"SELECT s.user_id, s.created_at, s.expires_at FROM sessions AS s "
            f"WHERE {_LIVE_SESSION}",
            _live_session_args(token, now),
        ).fetchone()
        if row is None:
            return None
        new_end = min(now + SESSION_TTL_SECONDS,
                      row["created_at"] + SESSION_MAX_LIFETIME_SECONDS)
        if new_end - row["expires_at"] >= SESSION_TOUCH_INTERVAL_SECONDS:
            with conn:
                conn.execute(
                    "UPDATE sessions SET expires_at = ? WHERE token_hash = ? AND expires_at < ?",
                    (new_end, _hash_token(token), new_end),
                )
                conn.execute("UPDATE users SET last_seen = ? WHERE id = ?",
                             (now, row["user_id"]))
        return row["user_id"]
    finally:
        conn.close()


def get_session_identity(token: str) -> tuple[int, str] | None:
    """(user_id, username) for a live token. Only a check, not activity."""
    if not token:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            f"""SELECT u.id, u.username
                 FROM sessions AS s
                 JOIN users AS u ON u.id = s.user_id
                WHERE {_LIVE_SESSION}""",
            _live_session_args(token, int(time.time())),
        ).fetchone()
    finally:
        conn.close()
    return (row["id"], row["username"]) if row else None


def delete_session(token: str) -> None:
    conn = get_connection()
    try:
        with conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))
    finally:
        conn.close()


def change_password(token: str, current: str, new: str) -> bool:
    """Set a new password for the session's user and end their other sessions.
    False if the session is not live."""
    identity = get_session_identity(token)
    if identity is None:
        return False
    user_id = identity[0]
    conn = get_connection()
    try:
        stored = conn.execute("SELECT password_hash FROM users WHERE id = ?",
                              (user_id,)).fetchone()["password_hash"]
        if len(current) > _MAX_PASSWORD or not verify_password(current, stored):
            raise InvalidInput("Your current password is wrong.")
        _check_password_length(new)
        new_hash = hash_password(new)  # slow: outside the write transaction
        with conn:
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user_id))
            conn.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                         (user_id, _hash_token(token)))
    finally:
        conn.close()
    return True


def reset_password(user_id: int) -> str | None:
    """A new temporary password (returned once) and no sessions left; None if
    there is no such user."""
    temporary = secrets.token_urlsafe(12)  # 16 characters
    new_hash = hash_password(temporary)
    conn = get_connection()
    try:
        with conn:
            if not conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                                (new_hash, user_id)).rowcount:
                return None
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
    finally:
        conn.close()
    return temporary
