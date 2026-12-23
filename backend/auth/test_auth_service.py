"""The auth service over real gRPC, on its own database."""

import asyncio
import socket

import grpc
import pytest

from backend.auth import server as auth_server
from backend.auth import store
from backend.generated import auth_pb2, auth_pb2_grpc

TOKEN = "internal-test-token"
INTERNAL = (("x-internal-token", TOKEN),)


@pytest.fixture
def auth_db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("DATABASE_KEY", "auth-test-key")
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", TOKEN)
    store.init_db()


def _run(scenario):
    async def wrapped():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = auth_server.create_server(port=port, host="127.0.0.1")
        await server.start()
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        try:
            await scenario(auth_pb2_grpc.AuthServiceStub(channel))
        finally:
            await channel.close()
            await server.stop(None)
    asyncio.run(wrapped())


async def _code(call):
    try:
        await call
    except grpc.aio.AioRpcError as exc:
        return exc.code()
    return grpc.StatusCode.OK


def test_register_login_validate_logout(auth_db):
    async def scenario(stub):
        user = await stub.Register(auth_pb2.RegisterRequest(
            username="anna", password="correct-horse"))
        login = await stub.Login(auth_pb2.LoginRequest(
            username="anna", password="correct-horse"))
        assert login.user_id == user.user_id and login.session_token
        valid = await stub.ValidateSession(auth_pb2.ValidateSessionRequest(
            session_token=login.session_token))
        assert (valid.valid, valid.user_id, valid.username) == (True, user.user_id, "anna")
        assert await _code(stub.Login(auth_pb2.LoginRequest(
            username="anna", password="wrong-password"))) == grpc.StatusCode.UNAUTHENTICATED
        await stub.Logout(auth_pb2.LogoutRequest(session_token=login.session_token))
        gone = await stub.ValidateSession(auth_pb2.ValidateSessionRequest(
            session_token=login.session_token))
        assert gone.valid is False
    _run(scenario)


def test_authenticate_session_needs_the_internal_token(auth_db):
    async def scenario(stub):
        await stub.Register(auth_pb2.RegisterRequest(username="ben", password="correct-horse"))
        login = await stub.Login(auth_pb2.LoginRequest(username="ben", password="correct-horse"))
        request = auth_pb2.AuthenticateSessionRequest(session_token=login.session_token)
        assert await _code(stub.AuthenticateSession(request)) == grpc.StatusCode.UNAUTHENTICATED
        found = await stub.AuthenticateSession(request, metadata=INTERNAL)
        assert (found.user_id, found.timezone) == (login.user_id, "UTC")
        assert await _code(stub.AuthenticateSession(
            auth_pb2.AuthenticateSessionRequest(session_token="nope"), metadata=INTERNAL)
        ) == grpc.StatusCode.UNAUTHENTICATED
        await stub.SetUserTimezone(auth_pb2.SetUserTimezoneRequest(
            user_id=login.user_id, timezone="Asia/Kathmandu"), metadata=INTERNAL)
        found = await stub.AuthenticateSession(request, metadata=INTERNAL)
        assert found.timezone == "Asia/Kathmandu"
    _run(scenario)


def _expires_at(token):
    conn = store.get_connection()
    try:
        return conn.execute("SELECT expires_at FROM sessions WHERE token_hash = ?",
                            (store._hash_token(token),)).fetchone()["expires_at"]
    finally:
        conn.close()


def test_authenticate_moves_idle_end_once_a_minute(auth_db, monkeypatch):
    user = store.register_user("cara", "correct-horse")
    clock = [1_000_000]
    monkeypatch.setattr(store.time, "time", lambda: clock[0])
    token = store.create_session(user)
    first = _expires_at(token)
    clock[0] += 30
    assert store.get_session_user(token) == user
    assert _expires_at(token) == first           # under a minute: not moved
    clock[0] += 60
    assert store.get_session_user(token) == user
    assert _expires_at(token) == clock[0] + store.SESSION_TTL_SECONDS


def test_validate_session_does_not_move_the_idle_end(auth_db, monkeypatch):
    user = store.register_user("dev", "correct-horse")
    clock = [1_000_000]
    monkeypatch.setattr(store.time, "time", lambda: clock[0])
    token = store.create_session(user)
    first = _expires_at(token)
    clock[0] += 120
    assert store.get_session_identity(token) == (user, "dev")
    assert _expires_at(token) == first


def test_login_purges_only_sessions(auth_db, monkeypatch):
    user = store.register_user("eve", "correct-horse")
    clock = [1_000_000]
    monkeypatch.setattr(store.time, "time", lambda: clock[0])
    old = store.create_session(user)
    clock[0] += store.SESSION_TTL_SECONDS + 1
    store.create_session(user)
    conn = store.get_connection()
    try:
        tables = {row["name"] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        hashes = [row["token_hash"] for row in conn.execute("SELECT token_hash FROM sessions")]
    finally:
        conn.close()
    assert store._hash_token(old) not in hashes and len(hashes) == 1
    assert tables <= {"users", "sessions", "sqlite_sequence"}


class _MemoryStore:
    """An S3Store stand-in: objects kept in a dict."""

    def __init__(self):
        self.objects = {}

    def put_bytes(self, key, data):
        self.objects[key] = data

    def get_bytes(self, key):
        return self.objects.get(key)

    def upload_file(self, path, key):
        with open(path, "rb") as file:
            self.objects[key] = file.read()

    def download_file(self, key, path):
        if key not in self.objects:
            return False
        with open(path, "wb") as file:
            file.write(self.objects[key])
        return True


def test_auth_backup_uses_its_own_object_names(auth_db):
    # Render's free plan has no disk: auth's database survives a deploy only
    # through its own snapshot, and must never overwrite chat's (app.db.enc).
    from backend.auth.main import auth_backup

    objects = _MemoryStore()
    backup = auth_backup(objects, prefix="p/", interval=60)
    backup.restore_and_claim()
    store.register_user("fay", "correct-horse")

    assert backup.backup_now() is True
    assert sorted(objects.objects) == ["p/auth-owner.json", "p/auth.db.enc"]


def test_a_taken_username_is_refused_with_its_message(auth_db):
    # Seen live: the encrypted database raises its own IntegrityError, so a
    # second sign-up said "Service temporarily unavailable."
    store.register_user("maya", "long-enough-1")
    with pytest.raises(store.UsernameTaken, match="Username already taken."):
        store.register_user("maya", "long-enough-2")


def test_username_taken_is_shown_to_users():
    # It reaches the browser through Register's ALREADY_EXISTS, with its message.
    assert issubclass(store.UsernameTaken, store.InvalidInput)


def test_sign_in_decisions_are_logged_without_the_username(auth_db, caplog):
    import logging

    async def scenario(stub):
        await stub.Register(auth_pb2.RegisterRequest(username="newperson", password="correct-horse"))
        assert await _code(stub.Login(auth_pb2.LoginRequest(
            username="newperson", password="wrong-password"))) == grpc.StatusCode.UNAUTHENTICATED

    with caplog.at_level(logging.INFO, logger="backend.auth"):
        _run(scenario)
    lines = [r.getMessage() for r in caplog.records if r.name.startswith("backend.auth")]
    assert any(line.startswith("User registered user_id=") for line in lines)
    assert "Login refused" in lines
    assert "newperson" not in caplog.text and "wrong-password" not in caplog.text


def test_new_users_get_random_ids_that_never_follow_on(auth_db):
    # Chat keeps data by user id. If auth's users ever fall behind chat's (a lost
    # backup, an empty start), a counter would hand an old id, and its data,
    # to the next person who registers. Random ids cannot be reused that way.
    ids = [store.register_user(f"user_{n}", "correct-horse") for n in range(5)]
    assert all(2**31 <= i < 2**53 for i in ids)  # above old ids, exact in JavaScript
    assert sorted(ids) != list(range(ids[0], ids[0] + 5))


def test_change_password_keeps_only_this_session(auth_db):
    uid = store.register_user("sam", "old-password")
    mine, other = store.create_session(uid), store.create_session(uid)
    assert store.change_password(mine, "old-password", "new-password")
    assert store.authenticate("sam", "old-password") is None
    assert store.authenticate("sam", "new-password") == uid
    assert store.get_session_identity(mine) and not store.get_session_identity(other)


@pytest.mark.parametrize("current,new", [("wrong-password", "new-password"),
                                         ("old-password", "short"),
                                         ("old-password", "x" * 129)])
def test_refused_change_changes_nothing(auth_db, current, new):
    uid = store.register_user("sam", "old-password")
    mine, other = store.create_session(uid), store.create_session(uid)
    with pytest.raises(store.InvalidInput):
        store.change_password(mine, current, new)
    assert store.authenticate("sam", "old-password") == uid
    assert store.get_session_identity(other)


def test_change_with_a_dead_session_changes_nothing(auth_db):
    uid = store.register_user("sam", "old-password")
    assert store.change_password("no-such-token", "old-password", "new-password") is False
    assert store.authenticate("sam", "old-password") == uid


def test_reset_ends_every_session(auth_db):
    uid = store.register_user("sam", "old-password")
    token = store.create_session(uid)
    temporary = store.reset_password(uid)
    assert len(temporary) == 16 and store.authenticate("sam", temporary) == uid
    assert not store.get_session_identity(token)
    assert store.reset_password(uid + 1) is None


def test_password_rpcs_need_the_token_and_map_errors(auth_db):
    async def scenario(stub):
        user = await stub.Register(auth_pb2.RegisterRequest(
            username="dana", password="correct-horse"))
        token = (await stub.Login(auth_pb2.LoginRequest(
            username="dana", password="correct-horse"))).session_token

        def change(current, session=token):
            return auth_pb2.ChangePasswordRequest(
                session_token=session, current_password=current, new_password="battery-staple")

        reset = auth_pb2.ResetPasswordRequest(user_id=user.user_id)
        assert await _code(stub.ChangePassword(change("correct-horse"))) \
            == grpc.StatusCode.UNAUTHENTICATED
        assert await _code(stub.ResetPassword(reset)) == grpc.StatusCode.UNAUTHENTICATED
        assert await _code(stub.ChangePassword(change("wrong-password"), metadata=INTERNAL)) \
            == grpc.StatusCode.INVALID_ARGUMENT
        assert await _code(stub.ChangePassword(change("x", "dead"), metadata=INTERNAL)) \
            == grpc.StatusCode.UNAUTHENTICATED
        await stub.ChangePassword(change("correct-horse"), metadata=INTERNAL)
        temporary = (await stub.ResetPassword(reset, metadata=INTERNAL)).temporary_password
        assert await stub.Login(auth_pb2.LoginRequest(username="dana", password=temporary))
        assert await _code(stub.ResetPassword(
            auth_pb2.ResetPasswordRequest(user_id=1), metadata=INTERNAL)) \
            == grpc.StatusCode.NOT_FOUND
    _run(scenario)
