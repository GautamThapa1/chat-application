"""Tracker cards over gRPC: list, save (with card edits) and dismiss."""

import grpc
import pytest

from backend.chat.proposal_testing import add_journal_entry, journal_entries, tracker_records, tracker_totals

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2
from backend.chat import db, trackers
from backend.chat.proposal_testing import pending, tracker
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401

LUNCH = {"category": "food", "event_date": "2026-12-01", "note": "lunch",
         "amounts": [{"unit": "money", "amount_x100": 45050}]}


def resolve(stub, metadata, chat, proposal, decision="save", edits=None):
    return stub.ResolveRecordProposal(chat_pb2.ResolveRecordProposalRequest(
        conversation_id=chat, proposal_id=proposal["proposal_id"], decision=decision,
        tracker_edits=edits), metadata=metadata)


def test_rpcs_list_save_and_dismiss(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    first = tracker(user_id, chat, "create", LUNCH)
    second = tracker(user_id, chat, "create", {**LUNCH, "category": "transport"})

    listed = stub.ListRecordProposals(
        chat_pb2.ListRecordProposalsRequest(conversation_id=chat), metadata=metadata)
    assert [p.tracker.category for p in listed.proposals] == ["food", "transport"]
    assert [(a.unit, a.amount) for a in listed.proposals[0].tracker.amounts] == [("money", 450.5)]

    edits = chat_pb2.TrackerFields(
        category="food", event_date="2026-12-01", note="dinner",
        amounts=[chat_pb2.TrackerAmount(unit="money", amount=500.25)])
    done = resolve(stub, metadata, chat, first, edits=edits)
    assert done.action == "create" and done.record_id > 0
    assert tracker_totals(user_id, None, None)["by_unit"] == {"money": 50025}

    assert resolve(stub, metadata, chat, second, "dismiss").status == "dismissed"
    for proposal in (first, second):  # saved once, dismissed: both gone
        again = resolve(stub, metadata, chat, proposal)
        assert (again.status, again.message) == ("refused", "This draft is no longer pending.")


def test_another_users_proposal_is_not_pending(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("someone_else", "correct-horse")
    other_chat = db.create_conversation(other, "B")["id"]
    proposal = tracker(other, other_chat, "create", LUNCH)
    for decision in ("save", "dismiss"):
        done = stub.ResolveRecordProposal(chat_pb2.ResolveRecordProposalRequest(
            conversation_id=other_chat, proposal_id=proposal["proposal_id"],
            decision=decision), metadata=metadata)
        assert done.status == "refused"
    listed = stub.ListRecordProposals(
        chat_pb2.ListRecordProposalsRequest(conversation_id=other_chat), metadata=metadata)
    assert list(listed.proposals) == [] and len(pending(other, other_chat)) == 1


@pytest.mark.parametrize("edit", [
    {"event_date": "2999-01-01"},
    {"amounts": [chat_pb2.TrackerAmount(unit="money", amount=1.234)]},
    {"amounts": [chat_pb2.TrackerAmount(unit="parsec", amount=1)]},
])
def test_bad_card_edits_are_refused_and_keep_the_proposal(grpc_runtime, edit):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    proposal = tracker(user_id, chat, "create", LUNCH)
    fields = {"category": "food", "event_date": "2026-12-01", "note": "",
              "amounts": [chat_pb2.TrackerAmount(unit="money", amount=1)], **edit}
    # Refused with a message for the card, either before the save
    # (INVALID_ARGUMENT) or by it (status "refused").
    try:
        done = resolve(stub, metadata, chat, proposal, edits=chat_pb2.TrackerFields(**fields))
    except grpc.RpcError as error:
        assert error.code() == grpc.StatusCode.INVALID_ARGUMENT
    else:
        assert done.status == "refused" and done.message
    assert len(pending(user_id, chat)) == 1 and tracker_records(user_id) == []
