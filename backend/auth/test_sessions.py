"""Sessions end after 15 minutes without activity, and 7 days after login at the latest.

Activity is `get_session_user` (AuthenticateSession, which the web app calls for
every request to a service). A bare validity check (`get_session_identity`: the socket's
per-frame check and /api/me) does not keep a session alive.
"""

import time as real_time

import pytest

from backend.auth import store as db

IDLE = 15 * 60


class Clock:
    """Stands in for the `time` module inside db, with a settable time()."""

    def __init__(self, now: float):
        self.now = now

    def time(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(real_time, name)


@pytest.fixture
def clock(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "sessions.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-key")
    db.init_db()
    fake = Clock(1_800_000_000)
    monkeypatch.setattr(db, "time", fake)
    return fake


@pytest.fixture
def user(clock):
    return db.register_user("session_user", "correct-horse-battery")


def test_the_limits_are_fifteen_minutes_idle_and_seven_days_in_all():
    assert db.SESSION_TTL_SECONDS == IDLE
    assert db.SESSION_MAX_LIFETIME_SECONDS == 7 * 24 * 3600


def test_an_idle_session_ends_after_fifteen_minutes(clock, user):
    token = db.create_session(user)
    clock.now += IDLE - 1
    assert db.get_session_identity(token) is not None
    clock.now += 2
    assert db.get_session_identity(token) is None
    assert db.get_session_user(token) is None


def test_activity_pushes_the_end_fifteen_minutes_ahead(clock, user):
    token = db.create_session(user)
    for _ in range(6):  # an hour and a half of steady use
        clock.now += IDLE - 60
        assert db.get_session_user(token) == user
    clock.now += IDLE - 1
    assert db.get_session_identity(token) is not None
    clock.now += 2
    assert db.get_session_user(token) is None


def test_a_bare_check_does_not_keep_a_session_alive(clock, user):
    token = db.create_session(user)
    start = clock.now
    for minutes in (5, 10, 14):  # heartbeat checks only
        clock.now = start + minutes * 60
        assert db.get_session_identity(token) is not None
    clock.now = start + IDLE + 1
    assert db.get_session_identity(token) is None


def test_activity_cannot_keep_a_session_past_seven_days(clock, user):
    token = db.create_session(user)
    end = clock.now + db.SESSION_MAX_LIFETIME_SECONDS
    while clock.now + IDLE - 60 < end:
        clock.now += IDLE - 60
        assert db.get_session_user(token) == user
    clock.now = end
    assert db.get_session_user(token) is None
    assert db.get_session_identity(token) is None


def test_activity_writes_at_most_once_a_minute(clock, user):
    token = db.create_session(user)

    def expires_at():
        conn = db.get_connection()
        try:
            return conn.execute("SELECT expires_at FROM sessions").fetchone()[0]
        finally:
            conn.close()

    first = expires_at()
    clock.now += 30
    db.get_session_user(token)
    assert expires_at() == first, "no write within the first minute"
    clock.now += 31
    db.get_session_user(token)
    assert expires_at() == clock.now + IDLE
