"""The journal and tracker cards' routes: list, Save and Dismiss."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.orchestrator.fake_auth import FakeAuth
from backend.generated import chat_pb2
from backend.orchestrator.record_proposals import router

JOURNAL = chat_pb2.RecordProposal(
    proposal_id="p1", type="journal", action="edit", record_id=3,
    journal=chat_pb2.JournalFields(
        title="T", content="C", event_date="2026-12-04", category="work", tags=["a"]),
    journal_before=chat_pb2.JournalFields(title="Old"), created_at=1)
TRACKER = chat_pb2.RecordProposal(
    proposal_id="p2", type="tracker", action="create",
    tracker=chat_pb2.TrackerFields(
        category="workout", event_date="2026-12-04", note="run",
        amounts=[chat_pb2.TrackerAmount(unit="km", amount=5)]), created_at=1)
TRACKER_EDITS = {"category": "food", "event_date": "2026-12-01", "note": "",
                 "amounts": [{"unit": "money", "amount": 350}]}


def client(resolved=None):
    stub = SimpleNamespace(
        ListRecordProposals=AsyncMock(return_value=chat_pb2.ListRecordProposalsResponse(
            proposals=[JOURNAL, TRACKER])),
        ResolveRecordProposal=AsyncMock(return_value=resolved or chat_pb2.ResolveRecordProposalResponse(
            status="saved", action="create", record_id=9)),
    )
    app = FastAPI()
    app.state.grpc_stub = stub
    app.state.auth_stub = FakeAuth()
    app.include_router(router)
    return TestClient(app), stub


def test_requires_a_session():
    api, stub = client()
    response = api.post("/api/conversations/2/record-proposals/p1", json={"decision": "save"})
    assert response.status_code == 401
    stub.ResolveRecordProposal.assert_not_awaited()


def test_list_gives_journal_and_tracker_cards():
    api, _ = client()
    api.cookies.set("session", "s")
    listed = api.get("/api/conversations/2/record-proposals").json()
    [card] = listed["journal"]
    assert card["proposal_id"] == "p1" and card["entry_id"] == 3 and card["tags"] == ["a"]
    assert card["before"]["title"] == "Old" and card["unchanged"] is False
    [record] = listed["trackers"]
    assert record["amounts"] == [{"unit": "km", "amount": 5}] and record["before"] is None


def test_save_forwards_the_edits_and_returns_the_record():
    api, stub = client()
    api.cookies.set("session", "s")
    response = api.post("/api/conversations/2/record-proposals/p2",
                        json={"decision": "save", "tracker_edits": TRACKER_EDITS})
    assert response.json() == {"status": "saved", "action": "create", "record_id": 9}
    sent = stub.ResolveRecordProposal.await_args.args[0]
    assert (sent.conversation_id, sent.proposal_id, sent.decision) == (2, "p2", "save")
    assert sent.tracker_edits.amounts[0].amount == 350 and not sent.HasField("journal_edits")


def test_refused_answer_is_409_with_its_message():
    api, _ = client(chat_pb2.ResolveRecordProposalResponse(
        status="refused", message="Could not save right now. Try again."))
    api.cookies.set("session", "s")
    response = api.post("/api/conversations/2/record-proposals/p1", json={"decision": "save"})
    assert response.status_code == 409
    assert response.json()["detail"] == "Could not save right now. Try again."


def test_bad_answers_are_rejected_before_the_service():
    api, stub = client()
    api.cookies.set("session", "s")
    for path, body in (("p1", {"decision": "maybe"}),
                       ("p1", {"decision": "save", "tracker_edits": {**TRACKER_EDITS, "amounts": []}}),
                       ("bad id!", {"decision": "save"})):
        response = api.post(f"/api/conversations/2/record-proposals/{path}", json=body)
        assert response.status_code in (404, 422)
    stub.ResolveRecordProposal.assert_not_awaited()
