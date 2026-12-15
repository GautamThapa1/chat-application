import grpc
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.orchestrator.fake_auth import FakeAuth
from backend.generated import chat_pb2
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
            chat_pb2.ClearCard(action="clear_trackers", scope="food", count=3)])),
        ConfirmClearCard=AsyncMock(return_value=chat_pb2.ConfirmClearCardResponse(
            action="clear_trackers", deleted_count=12)),
        DismissClearCard=AsyncMock(return_value=chat_pb2.DismissClearCardResponse(success=True)),
    )
    for name, value in overrides.items():
        setattr(stub, name, value)
    app = FastAPI()
    app.state.grpc_stub = stub
    app.state.auth_stub = FakeAuth()
    app.include_router(router)
    api = TestClient(app)
    return api, stub


def test_requires_a_session():
    api, stub = client()
    assert api.get("/api/conversations/1/clear-cards").status_code == 401
    stub.ListClearCards.assert_not_awaited()


def test_list_confirm_and_dismiss():
    api, stub = client()
    api.cookies.set("session", "tok")
    assert api.get("/api/conversations/4/clear-cards").json() == {"cards": [
        {"action": "clear_trackers", "scope": "food", "count": 3}]}
    assert stub.ListClearCards.await_args.args[0].items_unread
    assert api.post("/api/conversations/4/clear-cards/clear_trackers/confirm").json() == {
        "action": "clear_trackers", "scope": "", "deleted_count": 12}
    sent = stub.ConfirmClearCard.await_args.args[0]
    assert (sent.conversation_id, sent.action) == (4, "clear_trackers")
    assert api.delete("/api/conversations/4/clear-cards/clear_notes").json() == {"ok": True}


def test_an_unknown_action_never_reaches_the_service():
    api, stub = client()
    api.cookies.set("session", "tok")
    assert api.post("/api/conversations/4/clear-cards/drop_tables/confirm").status_code == 422
    stub.ConfirmClearCard.assert_not_awaited()


def test_an_expired_card_is_a_404_with_its_reason():
    import grpc
    api, _ = client(ConfirmClearCard=AsyncMock(side_effect=Failure(
        grpc.StatusCode.NOT_FOUND, "This request has expired or was already answered. Ask again.")))
    api.cookies.set("session", "tok")
    answer = api.post("/api/conversations/4/clear-cards/clear_journal/confirm")
    assert answer.status_code == 404 and "expired" in answer.json()["detail"]


def test_journal_cards_are_confirmed_by_chat_and_any_card_dismissed():
    api, stub = client()
    api.cookies.set("session", "tok")
    assert api.post("/api/conversations/4/clear-cards/clear_journal/confirm").status_code == 200
    assert stub.ConfirmClearCard.await_args.args[0].action == "clear_journal"
    for action in ("clear_memories", "clear_journal"):
        assert api.delete(f"/api/conversations/4/clear-cards/{action}").json() == {"ok": True}
        assert stub.DismissClearCard.await_args.args[0].action == action


def test_a_single_delete_card_is_dismissed_by_its_id():
    api, stub = client()
    api.cookies.set("session", "tok")
    api.delete("/api/conversations/4/clear-cards/delete_note?scope=7")
    assert stub.DismissClearCard.await_args.args[0].scope == "7"
    # Only an id fits: the scope can never carry anything else.
    assert api.post("/api/conversations/4/clear-cards/delete_note/confirm?scope=7%20OR%201").status_code == 422
