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
            action="clear_tasks", deleted_count=12)),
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
    assert api.post("/api/conversations/4/clear-cards/clear_tasks/confirm").json() == {
        "action": "clear_tasks", "scope": "", "deleted_count": 12}
    sent = stub.ConfirmClearCard.await_args.args[0]
    assert (sent.conversation_id, sent.action) == (4, "clear_tasks")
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
    answer = api.post("/api/conversations/4/clear-cards/clear_tasks/confirm")
    assert answer.status_code == 404 and "expired" in answer.json()["detail"]


def test_memories_and_journal_cards_can_be_confirmed_and_dismissed():
    api, stub = client()
    api.cookies.set("session", "tok")
    for action in ("clear_memories", "clear_journal"):
        assert api.post(f"/api/conversations/4/clear-cards/{action}/confirm").status_code == 200
        assert stub.ConfirmClearCard.await_args.args[0].action == action
        assert api.delete(f"/api/conversations/4/clear-cards/{action}").json() == {"ok": True}
        assert stub.DismissClearCard.await_args.args[0].action == action


def test_a_single_delete_card_has_a_title_and_is_picked_by_its_id():
    api, stub = client(ListClearCards=AsyncMock(return_value=chat_pb2.ListClearCardsResponse(cards=[
        chat_pb2.ClearCard(action="delete_note", scope="7", count=1, title="Packing list"),
        chat_pb2.ClearCard(action="clear_tasks", scope="", count=3)])))
    api.cookies.set("session", "tok")
    assert api.get("/api/conversations/4/clear-cards").json() == {"cards": [
        {"action": "delete_note", "scope": "7", "count": 1, "title": "Packing list"},
        {"action": "clear_tasks", "scope": "", "count": 3}]}

    api.post("/api/conversations/4/clear-cards/delete_note/confirm?scope=7")
    sent = stub.ConfirmClearCard.await_args.args[0]
    assert (sent.action, sent.scope) == ("delete_note", "7")
    api.delete("/api/conversations/4/clear-cards/delete_note?scope=7")
    assert stub.DismissClearCard.await_args.args[0].scope == "7"
    # Only an id fits: the scope can never carry anything else.
    assert api.post("/api/conversations/4/clear-cards/delete_note/confirm?scope=7%20OR%201").status_code == 422
