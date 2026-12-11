"""Saving a stopped reply reports when the full reply was already saved."""

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "late.db"))
    monkeypatch.setenv("DATABASE_KEY", "late-test-key")
    db.init_db()
    user = make_user("late_user", "correct-horse")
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


# The service saves a claimed Stop itself; the orchestrator's save is a backup.

def stop_save(chat, reply, **kwargs):
    user, conversation = chat
    return db.save_conversation(
        user, conversation, "question", reply, "r1", stop_save=True, **kwargs)


def test_a_save_that_requires_a_claim_writes_nothing_without_one(chat):
    assert stop_save(chat, "partial", require_claim=True) == "not_claimed"
    assert replies(chat) == []
    # The request is not taken: the full reply can still be saved.
    assert save(chat, "partial and the rest") == "saved"


def test_a_save_that_requires_a_claim_saves_a_claimed_stop(chat):
    user, conversation = chat
    db.claim_stop(user, conversation, "r1")
    assert stop_save(chat, "partial and more", require_claim=True) == "saved"
    assert replies(chat) == ["partial and more"]


def test_the_backup_stop_save_after_the_service_saved_is_saved(chat):
    # The service saw more text than the orchestrator: both are the stop's save.
    user, conversation = chat
    db.claim_stop(user, conversation, "r1")
    stop_save(chat, "partial and more", require_claim=True)
    assert stop_save(chat, "partial") == "saved"
    assert replies(chat) == ["partial and more"]


def test_a_stop_save_after_the_full_reply_still_says_completed(chat):
    assert save(chat, "partial and the rest") == "saved"
    assert stop_save(chat, "partial") == "already_completed"


def draft(chat, content, **kwargs):
    user, conversation = chat
    assistant = next(m["id"] for m in db.get_conversation_messages(*chat)
                     if m["role"] == "assistant")
    revision = db.conversation_revision(user, conversation)
    return db.save_stopped_draft(
        user, conversation, "regenerate", assistant, content, "", "r2",
        revision, **kwargs)


def test_a_draft_that_requires_a_claim_writes_nothing_without_one(chat):
    save(chat, "answer")
    assert draft(chat, "partial", require_claim=True) == "not_claimed"
    assert db.list_stopped_drafts(*chat) == []


def test_a_draft_that_requires_a_claim_saves_a_claimed_stop(chat):
    user, conversation = chat
    save(chat, "answer")
    db.claim_stop(user, conversation, "r2")
    assert draft(chat, "partial and more", require_claim=True) == "saved"
    assert draft(chat, "partial") == "saved"  # the orchestrator's backup
    assert [d["content"] for d in db.list_stopped_drafts(*chat)] == ["partial and more"]


def test_a_save_that_requires_a_claim_needs_a_request_id(chat):
    user, conversation = chat
    assert db.save_conversation(
        user, conversation, "question", "partial", "",
        stop_save=True, require_claim=True) == "not_claimed"
    assert replies(chat) == []
