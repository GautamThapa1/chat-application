"""Tracker draft cards over gRPC: list, confirm (with card edits) and dismiss."""

import grpc
import pytest

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2
from backend.chat import db, trackers
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401

LUNCH = {"category": "food", "event_date": "2026-12-01", "note": "lunch",
         "amounts": [{"unit": "money", "amount_x100": 45050}]}


def test_rpcs_list_confirm_and_dismiss(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    first = trackers.create_draft(user_id, chat, "create", LUNCH)
    second = trackers.create_draft(user_id, chat, "create", {**LUNCH, "category": "transport"})

    listed = stub.ListTrackerDrafts(
        chat_pb2.ListTrackerDraftsRequest(conversation_id=chat), metadata=metadata)
    assert [d.fields.category for d in listed.drafts] == ["food", "transport"]
    assert [(a.unit, a.amount) for a in listed.drafts[0].fields.amounts] == [("money", 450.5)]

    edits = chat_pb2.TrackerFields(
        category="food", event_date="2026-12-01", note="dinner",
        amounts=[chat_pb2.TrackerAmount(unit="money", amount=500.25)])
    done = stub.ConfirmTrackerDraft(
        chat_pb2.ConfirmTrackerDraftRequest(draft_id=first["draft_id"], edits=edits),
        metadata=metadata)
    assert done.action == "create" and done.record_id > 0
    assert trackers.totals(user_id, None, None)["by_unit"] == {"money": 50025}

    stub.DismissTrackerDraft(
        chat_pb2.DismissTrackerDraftRequest(draft_id=second["draft_id"]), metadata=metadata)
    for draft in (first, second):  # confirmed once, dismissed: both gone
        with pytest.raises(grpc.RpcError) as error:
            stub.ConfirmTrackerDraft(
                chat_pb2.ConfirmTrackerDraftRequest(draft_id=draft["draft_id"]),
                metadata=metadata)
        assert error.value.code() == grpc.StatusCode.NOT_FOUND


def test_another_users_draft_is_not_found(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("someone_else", "correct-horse")
    other_chat = db.create_conversation(other, "B")["id"]
    draft = trackers.create_draft(other, other_chat, "create", LUNCH)
    for call in (stub.ConfirmTrackerDraft, stub.DismissTrackerDraft):
        request_type = (chat_pb2.ConfirmTrackerDraftRequest if call == stub.ConfirmTrackerDraft
                        else chat_pb2.DismissTrackerDraftRequest)
        with pytest.raises(grpc.RpcError) as error:
            call(request_type(draft_id=draft["draft_id"]), metadata=metadata)
        assert error.value.code() == grpc.StatusCode.NOT_FOUND
    listed = stub.ListTrackerDrafts(
        chat_pb2.ListTrackerDraftsRequest(conversation_id=other_chat), metadata=metadata)
    assert list(listed.drafts) == []


@pytest.mark.parametrize("edit", [
    {"event_date": "2999-01-01"},
    {"amounts": [chat_pb2.TrackerAmount(unit="money", amount=1.234)]},
    {"amounts": [chat_pb2.TrackerAmount(unit="parsec", amount=1)]},
])
def test_bad_card_edits_are_refused_and_keep_the_draft(grpc_runtime, edit):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    draft = trackers.create_draft(user_id, chat, "create", LUNCH)
    fields = {"category": "food", "event_date": "2026-12-01", "note": "",
              "amounts": [chat_pb2.TrackerAmount(unit="money", amount=1)], **edit}
    with pytest.raises(grpc.RpcError) as error:
        stub.ConfirmTrackerDraft(chat_pb2.ConfirmTrackerDraftRequest(
            draft_id=draft["draft_id"], edits=chat_pb2.TrackerFields(**fields)),
            metadata=metadata)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert len(trackers.list_drafts(user_id, chat)) == 1
