"""Confirming and dismissing journal drafts, by card (RPC) or typed reply."""

import time

import grpc
import pytest

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2
from backend.chat import db, journal
from backend.chat.test_chat_stream import (  # noqa: F401 - fixture
    _chunk, _Context, _GeminiClient, _request, chat_setup,
)
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.llm.turn_control import journal_offer

FIELDS = {"title": "Proposal", "content": "Done.", "event_date": "2026-12-04",
          "category": "work", "tags": ["client"]}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "jc.db"))
    monkeypatch.setenv("DATABASE_KEY", "journal-confirm-key")
    db.init_db()
    return make_user("jc_user", "correct-horse")


def entries(user_id):
    return journal.get_entries(user_id, journal.matching_ids(user_id, None, None))


def create(user_id, conversation, **changes):
    return journal.create_draft(user_id, conversation, "create", {**FIELDS, **changes})


def change(user_id, conversation, entry, action, **changes):
    return journal.create_draft(
        user_id, conversation, action, {**entry, **changes}, entry["id"],
        journal.entry_version(entry))


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "A")["id"]


def test_confirm_saves_the_shown_fields_once(user, chat):
    draft = create(user, chat)
    result = journal.confirm_draft(user, draft["draft_id"])
    assert result["action"] == "create" and result["title"] == "Proposal"
    assert [e["tags"] for e in entries(user)] == [["client"]]
    assert journal.confirm_draft(user, draft["draft_id"]) is None
    assert len(entries(user)) == 1 and journal.list_drafts(user, chat) == []


def test_confirm_with_edits(user, chat):
    draft = create(user, chat)
    journal.confirm_draft(user, draft["draft_id"], {**FIELDS, "title": "Edited"})
    assert [e["title"] for e in entries(user)] == ["Edited"]


def test_bad_edits_keep_the_draft(user, chat):
    draft = create(user, chat)
    with pytest.raises(db.InvalidInput):
        journal.confirm_draft(user, draft["draft_id"], {**FIELDS, "category": "x"})
    assert entries(user) == [] and journal.list_drafts(user, chat)


@pytest.mark.parametrize("how", ["expired", "other user", "deleted chat"])
def test_unavailable_drafts_are_not_found(user, chat, monkeypatch, how):
    draft = create(user, chat)
    who = user
    if how == "expired":
        later = time.time() + journal.DRAFT_TTL_SECONDS + 1
        monkeypatch.setattr(journal.time, "time", lambda: later)
    elif how == "other user":
        who = make_user("other", "correct-horse")
    else:
        db.delete_conversation(user, chat)
    assert journal.confirm_draft(who, draft["draft_id"]) is None
    assert journal.dismiss_draft(who, draft["draft_id"]) is False
    assert entries(user) == []


def saved(user_id, chat):
    journal.confirm_draft(user_id, create(user_id, chat)["draft_id"])
    return entries(user_id)[0]


def test_edit_applies_on_confirm_and_stale_ones_are_refused(user, chat):
    entry = saved(user, chat)
    first = change(user, chat, entry, "edit", content="First")
    second = change(user, chat, entry, "edit", content="Second")
    assert entries(user)[0]["content"] == "Done."
    journal.confirm_draft(user, first["draft_id"])
    with pytest.raises(db.InvalidInput, match="changed after the card"):
        journal.confirm_draft(user, second["draft_id"])
    assert entries(user)[0]["content"] == "First"


def test_saving_an_unchanged_edit_is_refused_and_keeps_the_card(user, chat):
    entry = saved(user, chat)
    draft = change(user, chat, entry, "edit")
    with pytest.raises(db.InvalidInput, match="Nothing was changed"):
        journal.confirm_draft(user, draft["draft_id"])
    assert [d["draft_id"] for d in journal.list_drafts(user, chat)] == [draft["draft_id"]]

    journal.confirm_draft(user, draft["draft_id"], {"content": "Edited by hand."})
    assert entries(user)[0]["content"] == "Edited by hand."


def test_delete_confirm_removes_the_entry_and_dismiss_keeps_it(user, chat):
    entry = saved(user, chat)
    keep = change(user, chat, entry, "delete")
    assert journal.dismiss_draft(user, keep["draft_id"]) and entries(user)
    gone = change(user, chat, entry, "delete")
    assert journal.confirm_draft(user, gone["draft_id"])["action"] == "delete"
    assert entries(user) == []


# ---- typed replies ----------------------------------------------------- #
def offer(user_id, chat, action="create"):
    draft = create(user_id, chat)
    db.save_conversation(
        user_id, chat, "I finished it",
        "Nice.\n\n" + journal_offer(draft["title"], action), "seed")
    return draft


def send(chat_setup, message, client=None, **fields):
    user_id, token, chat, handler_for = chat_setup
    client = client or _GeminiClient([_chunk("From the model.")])
    events = list(handler_for(client).unary_stream(
        _request(chat, message=message, request_id="typed", **fields), _Context(token)))
    return events, client


@pytest.mark.parametrize("word", ["yes", "Yes please!", "YES."])
def test_typed_yes_saves_without_a_model_call(chat_setup, word):
    user_id, _, chat, _ = chat_setup
    offer(user_id, chat)
    events, client = send(chat_setup, word, mode="message")
    assert events[-1].completed.full_text == (
        "📔 Saved to your journal: Proposal (4 December 2026)")
    assert len(entries(user_id)) == 1 and client.models.stream_calls == []


def test_typed_no_dismisses(chat_setup):
    user_id, _, chat, _ = chat_setup
    offer(user_id, chat)
    events, _ = send(chat_setup, "no", mode="message")
    assert events[-1].completed.full_text == "Dismissed. Nothing was saved."
    assert entries(user_id) == [] and journal.list_drafts(user_id, chat) == []


@pytest.mark.parametrize("word", ["haan", "yes, and add a task", "sí"])
def test_other_words_go_to_the_model(chat_setup, word):
    user_id, _, chat, _ = chat_setup
    offer(user_id, chat)
    events, _ = send(chat_setup, word, mode="message")
    assert events[-1].completed.full_text == "From the model."
    assert entries(user_id) == []


def test_yes_after_another_reply_goes_to_the_model(chat_setup):
    user_id, _, chat, _ = chat_setup
    offer(user_id, chat)
    db.save_conversation(user_id, chat, "q", "Shall I continue?", "seed2")
    events, _ = send(chat_setup, "yes", mode="message")
    assert events[-1].completed.full_text == "From the model."
    assert entries(user_id) == []


def test_editing_a_message_to_yes_confirms_nothing(chat_setup):
    user_id, _, chat, _ = chat_setup
    offer(user_id, chat)
    db.save_conversation(user_id, chat, "later", "ok", "seed3")
    last = db.get_conversation_messages(user_id, chat)[-2]["id"]
    send(chat_setup, "yes", mode="edit", message_id=last)
    assert entries(user_id) == []


# ---- RPCs ----------------------------------------------------------------- #
def test_rpcs_list_confirm_and_dismiss(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    first = create(user_id, chat)
    second = create(user_id, chat, title="Other")
    listed = stub.ListJournalDrafts(
        chat_pb2.ListJournalDraftsRequest(conversation_id=chat), metadata=metadata)
    assert [d.fields.title for d in listed.drafts] == ["Proposal", "Other"]
    done = stub.ConfirmJournalDraft(
        chat_pb2.ConfirmJournalDraftRequest(draft_id=first["draft_id"]),
        metadata=metadata)
    assert done.title == "Proposal" and len(entries(user_id)) == 1
    stub.DismissJournalDraft(
        chat_pb2.DismissJournalDraftRequest(draft_id=second["draft_id"]),
        metadata=metadata)
    with pytest.raises(grpc.RpcError) as error:
        stub.ConfirmJournalDraft(
            chat_pb2.ConfirmJournalDraftRequest(draft_id=second["draft_id"]),
            metadata=metadata)
    assert error.value.code() == grpc.StatusCode.NOT_FOUND
    with pytest.raises(grpc.RpcError) as error:
        stub.ListJournalDrafts(chat_pb2.ListJournalDraftsRequest(conversation_id=chat))
    assert error.value.code() == grpc.StatusCode.UNAUTHENTICATED


def test_card_edits_cannot_set_a_future_date(user, chat):
    draft = create(user, chat)
    with pytest.raises(db.InvalidInput, match="future"):
        journal.confirm_draft(user, draft["draft_id"], {**FIELDS, "event_date": "2999-01-01"})
    assert entries(user) == [] and journal.list_drafts(user, chat)
