import grpc
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.orchestrator.fake_auth import FakeAuth
from backend.generated import chat_pb2, records_pb2
from backend.orchestrator.clear_cards import router


class Failure(grpc.aio.AioRpcError):
    def __init__(self, code, details):
        self._c, self._d = code, details

    def code(self):
        return self._c

    def details(self):
        return self._d


def client(**overrides):
    stub = SimpleNamespace(
        ListClearCards=AsyncMock(return_value=chat_pb2.ListClearCardsResponse(cards=[
            chat_pb2.ClearCard(action="clear_trackers", scope="food")])),
        ClaimClearCard=AsyncMock(return_value=chat_pb2.ClaimedClearCard(
            key="k", scope="food")),
        FinishClearCard=AsyncMock(return_value=chat_pb2.FinishClearCardResponse()),
        ClearJournalQuestions=AsyncMock(return_value=chat_pb2.ClearJournalQuestionsResponse()),
        DismissClearCard=AsyncMock(return_value=chat_pb2.DismissClearCardResponse(success=True)),
    )
    for name, value in overrides.items():
        setattr(stub, name, value)
    records = SimpleNamespace(
        ListTrackerRecords=AsyncMock(return_value=records_pb2.TrackerRecords(total=3)),
        ClearTrackerRecords=AsyncMock(return_value=records_pb2.Deleted(count=12)),
        ClearJournal=AsyncMock(return_value=records_pb2.Deleted(count=2)),
    )
    app = FastAPI()
    app.state.grpc_stub = stub
    app.state.records_stub = records
    app.state.auth_stub = FakeAuth()
    app.include_router(router)
    api = TestClient(app)
    return api, stub, records


def test_requires_a_session():
    api, stub, _ = client()
    assert api.get("/api/conversations/1/clear-cards").status_code == 401
    stub.ListClearCards.assert_not_awaited()


def test_list_confirm_and_dismiss():
    api, stub, records = client()
    api.cookies.set("session", "tok")
    assert api.get("/api/conversations/4/clear-cards").json() == {"cards": [
        {"action": "clear_trackers", "scope": "food", "count": 3}]}
    assert api.post("/api/conversations/4/clear-cards/clear_trackers/confirm").json() == {
        "action": "clear_trackers", "scope": "food", "deleted_count": 12}
    cleared = records.ClearTrackerRecords.await_args.args[0]
    assert (cleared.category, cleared.key) == ("food", "clear:k")  # the stored scope
    sent = stub.FinishClearCard.await_args.args[0]
    assert (sent.conversation_id, sent.action) == (4, "clear_trackers")
    assert api.delete("/api/conversations/4/clear-cards/clear_notes").json() == {"ok": True}


def test_an_unknown_action_never_reaches_the_service():
    api, stub, _ = client()
    api.cookies.set("session", "tok")
    assert api.post("/api/conversations/4/clear-cards/drop_tables/confirm").status_code == 422
    stub.ClaimClearCard.assert_not_awaited()


def test_an_expired_card_is_a_404_with_its_reason_and_deletes_nothing():
    api, _, records = client(ClaimClearCard=AsyncMock(side_effect=Failure(
        grpc.StatusCode.NOT_FOUND, "This request has expired or was already answered. Ask again.")))
    api.cookies.set("session", "tok")
    answer = api.post("/api/conversations/4/clear-cards/clear_journal/confirm")
    assert answer.status_code == 404 and "expired" in answer.json()["detail"]
    records.ClearJournal.assert_not_awaited()


def test_the_journal_card_also_drops_saved_journal_questions():
    api, stub, records = client(ClaimClearCard=AsyncMock(
        return_value=chat_pb2.ClaimedClearCard(key="j", scope="")))
    api.cookies.set("session", "tok")
    assert api.post("/api/conversations/4/clear-cards/clear_journal/confirm").json()[
        "deleted_count"] == 2
    stub.ClearJournalQuestions.assert_awaited_once()
    for action in ("clear_memories", "clear_journal"):
        assert api.delete(f"/api/conversations/4/clear-cards/{action}").json() == {"ok": True}
        assert stub.DismissClearCard.await_args.args[0].action == action


def test_a_single_delete_card_is_dismissed_by_its_id():
    api, stub, _ = client()
    api.cookies.set("session", "tok")
    api.delete("/api/conversations/4/clear-cards/delete_note?scope=7")
    assert stub.DismissClearCard.await_args.args[0].scope == "7"
    # Only an id fits: the scope can never carry anything else.
    assert api.post("/api/conversations/4/clear-cards/delete_note/confirm?scope=7%20OR%201").status_code == 422
