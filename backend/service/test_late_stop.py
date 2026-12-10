"""Saving a stopped reply reports when the full reply was already saved."""

import pytest

from backend.service import db


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "late.db"))
    monkeypatch.setenv("DATABASE_KEY", "late-test-key")
    db.init_db()
    user = db.register_user("late_user", "correct-horse")
    return user, db.create_conversation(user, "Late")["id"]


def save(chat, reply, request_id="r1"):
    user, conversation = chat
    return db.save_conversation(user, conversation, "question", reply, request_id)


def replies(chat):
    return [m["content"] for m in db.get_conversation_messages(*chat)
            if m["role"] == "assistant"]


def test_a_first_save_is_saved(chat):
    assert save(chat, "partial") == "saved"


def test_stop_after_the_full_reply_reports_it_finished(chat):
    assert save(chat, "partial and the rest") == "saved"
    assert save(chat, "partial") == "already_completed"
    assert replies(chat) == ["partial and the rest"]


def test_repeating_the_same_save_is_still_saved(chat):
    save(chat, "partial")
    assert save(chat, "partial") == "saved"
    assert replies(chat) == ["partial"]


def test_claimed_stop_blocks_the_full_reply(chat):
    user, conversation = chat
    assert db.claim_stop(user, conversation, "r1") == "claimed"
    with pytest.raises(db.ReplyStopped):
        save(chat, "partial and the rest")
    assert db.save_conversation(
        user, conversation, "question", "partial", "r1", stop_save=True) == "saved"
    assert replies(chat) == ["partial"]


def test_claim_after_the_full_reply_says_completed(chat):
    user, conversation = chat
    assert save(chat, "partial and the rest") == "saved"
    assert db.claim_stop(user, conversation, "r1") == "already_completed"


def test_claiming_twice_is_still_claimed(chat):
    user, conversation = chat
    assert db.claim_stop(user, conversation, "r1") == "claimed"
    assert db.claim_stop(user, conversation, "r1") == "claimed"


def test_claim_in_an_unknown_conversation_is_not_found(chat):
    user, conversation = chat
    with pytest.raises(db.ConversationNotFound):
        db.claim_stop(user, conversation + 99, "r1")
