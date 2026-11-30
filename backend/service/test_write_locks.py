"""Saving a reply checks for a duplicate inside the same write transaction.

Python's sqlite3 runs a SELECT outside any transaction and starts one only at
the first write. So two saves of the same request (on Stop, the orchestrator
and the service both save) could both pass the duplicate check, and the second
then failed with a UNIQUE constraint error. BEGIN IMMEDIATE takes the write
lock before the check, so the second save waits, sees the first, and returns.
"""

import threading

import pytest

from backend.service import db


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "locks.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setattr(db.note_vector_index, "delete_points", lambda *args: None)
    db.init_db()
    user_id = db.register_user("lock_user", "correct-horse")
    conversation_id = db.create_conversation(user_id, "Chat")["id"]
    db.save_conversation(user_id, conversation_id, "Question", "Answer", "seed")
    return user_id, conversation_id


def pause_after_duplicate_check(monkeypatch):
    """Make each save wait after its duplicate check until the other has checked too.

    With the lock taken first, the second save cannot reach its check while the
    first waits here; the barrier then times out and the first one carries on.
    """
    both_checked = threading.Barrier(2, timeout=1)
    real_get_connection = db.get_connection

    class PausingConnection:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            cursor = self._conn.execute(sql, *args)
            if "SELECT 1 FROM conversation_response_requests" in sql:
                try:
                    both_checked.wait()
                except threading.BrokenBarrierError:
                    pass
            return cursor

        def __getattr__(self, name):
            return getattr(self._conn, name)

        def __enter__(self):
            self._conn.__enter__()
            return self

        def __exit__(self, *exc):
            return self._conn.__exit__(*exc)

    monkeypatch.setattr(db, "get_connection", lambda: PausingConnection(real_get_connection()))
    return lambda: monkeypatch.setattr(db, "get_connection", real_get_connection)


def run_twice_at_once(function):
    errors = []

    def target():
        try:
            function()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=target) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    return errors


def test_two_saves_of_one_stopped_reply_both_succeed_and_save_once(chat, monkeypatch):
    user_id, conversation_id = chat
    restore = pause_after_duplicate_check(monkeypatch)

    errors = run_twice_at_once(lambda: db.save_conversation(
        user_id, conversation_id, "Stopped", "Partial", "stopped"))

    restore()
    assert errors == []
    contents = [m["content"] for m in db.get_conversation_messages(user_id, conversation_id)]
    assert contents == ["Question", "Answer", "Stopped", "Partial"]


def test_two_saves_of_one_regeneration_both_succeed(chat, monkeypatch):
    user_id, conversation_id = chat
    answer_id = db.get_conversation_messages(user_id, conversation_id)[1]["id"]
    restore = pause_after_duplicate_check(monkeypatch)

    results = []
    errors = run_twice_at_once(lambda: results.append(db.replace_assistant_response(
        user_id, conversation_id, answer_id, "New answer", "regen")))

    restore()
    assert errors == []
    assert results == [True, True]
    contents = [m["content"] for m in db.get_conversation_messages(user_id, conversation_id)]
    assert contents == ["Question", "New answer"]
