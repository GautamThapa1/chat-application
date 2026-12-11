"""scripts/migrate_auth.py moves users and sessions from the chat DB to auth's."""

import importlib.util
import time
from pathlib import Path

import pytest

from backend.auth import store
from backend.chat import db

ROOT = Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location(
        "migrate_auth", ROOT / "scripts" / "migrate_auth.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def old_chat_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "migrate-test-key")
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "auth.db"))
    db.init_db()
    # The chat database as it was before the auth service: users with password
    # hashes, and a sessions table.
    conn = db.get_connection()
    with conn:
        conn.execute("""CREATE TABLE sessions (
            token_hash TEXT PRIMARY KEY,
            user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL)""")
        anna = conn.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            ("anna", store.hash_password("correct-horse"))).lastrowid
        ben = conn.execute(
            "INSERT INTO users (username, password_hash, timezone) VALUES (?, ?, ?)",
            ("ben_b", store.hash_password("battery-staple"), "Asia/Kathmandu")).lastrowid
        token = "anna-session-token"
        now = int(time.time())
        conn.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                     (store._hash_token(token), anna, now, now + 900))
    conn.close()
    chat = db.create_conversation(anna, "Plans")["id"]
    db.save_conversation(anna, chat, "Hello", "Hi there", "r1")
    return tmp_path, anna, ben, token, chat


def test_migration_moves_users_and_sessions_and_keeps_chats(old_chat_db):
    tmp_path, anna, ben, token, chat = old_chat_db

    _script().main(["--chat-db", str(tmp_path / "app.db"), "--auth-db", str(tmp_path / "auth.db")])

    assert store.authenticate("anna", "correct-horse") == anna
    assert store.authenticate("ben_b", "battery-staple") == ben
    assert store.get_user_timezone(ben) == "Asia/Kathmandu"
    assert store.get_session_user(token) == anna
    conn = db.get_connection()
    try:
        users = {row["id"]: (row["username"], row["password_hash"])
                 for row in conn.execute("SELECT id, username, password_hash FROM users")}
        sessions = conn.execute("SELECT count(*) FROM sessions").fetchone()[0]
    finally:
        conn.close()
    assert users == {anna: (f"user-{anna}", ""), ben: (f"user-{ben}", "")}
    assert sessions == 0
    assert [m["content"] for m in db.get_conversation_messages(anna, chat)] == ["Hello", "Hi there"]


def test_migration_refuses_a_second_run(old_chat_db):
    tmp_path = old_chat_db[0]
    args = ["--chat-db", str(tmp_path / "app.db"), "--auth-db", str(tmp_path / "auth.db")]
    _script().main(args)
    with pytest.raises(SystemExit, match="already has users"):
        _script().main(args)


def test_a_run_stopped_before_blanking_chat_is_finished_on_rerun(old_chat_db):
    tmp_path, anna = old_chat_db[0], old_chat_db[1]
    args = ["--chat-db", str(tmp_path / "app.db"), "--auth-db", str(tmp_path / "auth.db")]
    _script().main(args)
    conn = db.get_connection()  # as if the run had stopped before its second step
    with conn:
        conn.execute("UPDATE users SET password_hash = 'scrypt$x' WHERE id = ?", (anna,))
    conn.close()

    _script().main(args)

    conn = db.get_connection()
    try:
        assert conn.execute("SELECT count(*) FROM users WHERE password_hash != ''"
                            ).fetchone()[0] == 0
    finally:
        conn.close()


def test_a_chat_database_without_sessions_still_migrates(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "migrate-test-key")
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "auth.db"))
    db.init_db()  # made after the auth service: no sessions table
    conn = db.get_connection()
    with conn:
        conn.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                     ("cara", store.hash_password("correct-horse")))
    conn.close()

    _script().main(["--chat-db", str(tmp_path / "app.db"), "--auth-db", str(tmp_path / "auth.db")])

    assert store.authenticate("cara", "correct-horse")


def test_auth_imports_existing_users_on_its_first_start(old_chat_db):
    # Render restores chat's database, then starts auth on an empty one: auth
    # copies the users (read-only on chat's file) so nobody is locked out.
    from backend.auth import legacy_import

    tmp_path, anna, ben, token, _ = old_chat_db
    store.init_db()

    assert legacy_import.import_from_chat_db(str(tmp_path / "app.db")) == 2
    assert store.authenticate("anna", "correct-horse") == anna
    assert store.get_session_user(token) == anna
    assert legacy_import.import_from_chat_db(str(tmp_path / "app.db")) == 0  # once only
    conn = db.get_connection()
    try:  # chat's copies are untouched: blanking stays a deliberate, manual step
        assert conn.execute("SELECT count(*) FROM users WHERE password_hash != ''"
                            ).fetchone()[0] == 2
    finally:
        conn.close()


def test_auth_import_without_a_chat_database_does_nothing(tmp_path, monkeypatch):
    from backend.auth import legacy_import

    monkeypatch.setenv("DATABASE_KEY", "migrate-test-key")
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "auth.db"))
    store.init_db()
    assert legacy_import.import_from_chat_db(str(tmp_path / "missing.db")) == 0
