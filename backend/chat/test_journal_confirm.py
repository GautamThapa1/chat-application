"""Saving and dismissing journal proposals, by card (RPC) or typed reply."""

import asyncio
import time

import grpc
import pytest

from backend.chat.proposal_testing import add_journal_entry, journal_entries, tracker_records, tracker_totals

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2
from backend.chat import db, journal, record_proposals
from backend.llm import proposals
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
    return journal_entries(user_id)


def pending(user_id, conversation):
    return asyncio.run(record_proposals.list_pending(user_id, conversation))


def _park(user_id, conversation, proposal):
    parked = asyncio.run(record_proposals._parked(user_id, conversation))
    asyncio.run(record_proposals.seed_pending(user_id, conversation, [*parked, proposal]))
    return proposal


def create(user_id, conversation, **changes):
    fields = journal.validate_fields({**FIELDS, **changes})
    return _park(user_id, conversation, proposals.new(
        "journal", "create", fields, summary=fields["title"]))


def change(user_id, conversation, entry, action, **changes):
    return _park(user_id, conversation, proposals.new(
        "journal", action, journal.validate_fields({**entry, **changes}),
        record_id=entry["id"], base_version=journal.entry_version(entry)))


def confirm(user_id, conversation, proposal, edits=None):
    """The outcome's record, None if no longer pending; refusals raise InvalidInput."""
    outcome = asyncio.run(record_proposals.resolve(
        user_id, conversation, proposal["proposal_id"], "save", edits))
    if outcome["status"] == "refused":
        if outcome["message"] in ("This draft is no longer pending.", "This draft expired."):
            return None
        raise db.InvalidInput(outcome["message"])
    return outcome["record"]


def dismiss(user_id, conversation, proposal):
    return asyncio.run(record_proposals.resolve(
        user_id, conversation, proposal["proposal_id"], "dismiss", None))["status"] == "dismissed"


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "A")["id"]


def test_confirm_saves_the_shown_fields_once(user, chat):
    draft = create(user, chat)
    result = confirm(user, chat, draft)
    assert result["action"] == "create" and result["title"] == "Proposal"
    assert [e["tags"] for e in entries(user)] == [["client"]]
    assert confirm(user, chat, draft) is None
    assert len(entries(user)) == 1 and pending(user, chat) == []


def test_confirm_with_edits(user, chat):
    draft = create(user, chat)
    confirm(user, chat, draft, {**FIELDS, "title": "Edited"})
    assert [e["title"] for e in entries(user)] == ["Edited"]


def test_bad_edits_keep_the_draft(user, chat):
    draft = create(user, chat)
    with pytest.raises(db.InvalidInput):
        confirm(user, chat, draft, {**FIELDS, "category": "x"})
    assert entries(user) == [] and pending(user, chat)


@pytest.mark.parametrize("how", ["expired", "other user", "deleted chat"])
def test_unavailable_drafts_are_not_found(user, chat, monkeypatch, how):
    draft = create(user, chat)
    who = user
    if how == "expired":
        later = time.time() + proposals.TTL_SECONDS + 1
        monkeypatch.setattr(record_proposals.time, "time", lambda: later)
    elif how == "other user":
        who = make_user("other", "correct-horse")
    else:
        db.delete_conversation(user, chat)
    assert confirm(who, chat, draft) is None
    assert dismiss(who, chat, draft) is False
    assert entries(user) == []


def saved(user_id, chat):
    confirm(user_id, chat, create(user_id, chat))
    return entries(user_id)[0]


def test_edit_applies_on_confirm_and_stale_ones_are_refused(user, chat):
    entry = saved(user, chat)
    first = change(user, chat, entry, "edit", content="First")
    second = change(user, chat, entry, "edit", content="Second")
    assert entries(user)[0]["content"] == "Done."
    confirm(user, chat, first)
    with pytest.raises(db.InvalidInput, match="changed after the card"):
        confirm(user, chat, second)
    assert entries(user)[0]["content"] == "First"


def test_saving_an_unchanged_edit_is_refused_and_keeps_the_card(user, chat):
    entry = saved(user, chat)
    draft = change(user, chat, entry, "edit")
    with pytest.raises(db.InvalidInput, match="Nothing was changed"):
        confirm(user, chat, draft)
    assert [d["proposal_id"] for d in pending(user, chat)] == [draft["proposal_id"]]

    confirm(user, chat, draft, {"content": "Edited by hand."})
    assert entries(user)[0]["content"] == "Edited by hand."


def test_delete_confirm_removes_the_entry_and_dismiss_keeps_it(user, chat):
    entry = saved(user, chat)
    keep = change(user, chat, entry, "delete")
    assert dismiss(user, chat, keep) and entries(user)
    gone = change(user, chat, entry, "delete")
    assert confirm(user, chat, gone)["action"] == "delete"
    assert entries(user) == []


# ---- typed replies ----------------------------------------------------- #
def offer(user_id, chat, action="create"):
    draft = create(user_id, chat)
    db.save_conversation(
        user_id, chat, "I finished it",
        "Nice.\n\n" + journal_offer(draft["fields"]["title"], action), "seed")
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
    assert entries(user_id) == [] and pending(user_id, chat) == []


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
def test_rpcs_list_save_and_dismiss(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    first = create(user_id, chat)
    second = create(user_id, chat, title="Other")
    listed = stub.ListRecordProposals(
        chat_pb2.ListRecordProposalsRequest(conversation_id=chat), metadata=metadata)
    assert [p.journal.title for p in listed.proposals] == ["Proposal", "Other"]
    done = stub.ResolveRecordProposal(chat_pb2.ResolveRecordProposalRequest(
        conversation_id=chat, proposal_id=first["proposal_id"], decision="save"),
        metadata=metadata)
    assert (done.status, done.action) == ("saved", "create") and len(entries(user_id)) == 1
    assert done.record_id == entries(user_id)[0]["id"]
    stub.ResolveRecordProposal(chat_pb2.ResolveRecordProposalRequest(
        conversation_id=chat, proposal_id=second["proposal_id"], decision="dismiss"),
        metadata=metadata)
    again = stub.ResolveRecordProposal(chat_pb2.ResolveRecordProposalRequest(
        conversation_id=chat, proposal_id=second["proposal_id"], decision="save"),
        metadata=metadata)
    assert (again.status, again.message) == ("refused", "This draft is no longer pending.")
    with pytest.raises(grpc.RpcError) as error:
        stub.ResolveRecordProposal(chat_pb2.ResolveRecordProposalRequest(
            conversation_id=chat, proposal_id="x", decision="maybe"), metadata=metadata)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    with pytest.raises(grpc.RpcError) as error:
        stub.ListRecordProposals(chat_pb2.ListRecordProposalsRequest(conversation_id=chat))
    assert error.value.code() == grpc.StatusCode.UNAUTHENTICATED


def test_card_edits_cannot_set_a_future_date(user, chat):
    draft = create(user, chat)
    with pytest.raises(db.InvalidInput, match="future"):
        confirm(user, chat, draft, {**FIELDS, "event_date": "2999-01-01"})
    assert entries(user) == [] and pending(user, chat)
