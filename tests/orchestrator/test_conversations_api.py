import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.orchestrator.fake_auth import USER_METADATA, FakeAuth
from backend.generated import chat_pb2, records_pb2
from backend.orchestrator import conversations, proposals
from backend.orchestrator.conversations import router


def conversation_stub():
    conversation = SimpleNamespace(
        conversation_id=11,
        title="Private chat",
        created_at="created",
        updated_at="updated",
    )
    message = SimpleNamespace(
        message_id=5,
        conversation_id=11,
        role="user",
        content="Hello",
        created_at="created",
        attachments=[],
    )
    stub = SimpleNamespace(
        ListConversations=AsyncMock(
            return_value=SimpleNamespace(
                conversations=[conversation],
                total_count=35,
            )
        ),
        CreateConversation=AsyncMock(
            return_value=SimpleNamespace(conversation=conversation)
        ),
        GetConversation=AsyncMock(
            return_value=SimpleNamespace(
                conversation=conversation,
                messages=[message],
                drafts=[SimpleNamespace(
                    draft_id=3, mode="regenerate", target_message_id=6,
                    prompt="", content="Partial", created_at="created",
                )],
            )
        ),
        DeleteStoppedDraft=AsyncMock(return_value=SimpleNamespace(success=True)),
        DeleteConversation=AsyncMock(return_value=SimpleNamespace(success=True)),
        SearchConversations=AsyncMock(
            return_value=SimpleNamespace(
                results=[
                    SimpleNamespace(
                        conversation_id=11,
                        title="Private chat",
                        excerpt="[USER] Find the deployment instructions",
                        updated_at="updated",
                        score=0.91,
                        message_start_id=5,
                        message_end_id=6,
                    )
                ]
            )
        ),
    )
    app = FastAPI()
    app.state.grpc_stub = stub
    app.state.auth_stub = FakeAuth()
    stub.records = SimpleNamespace(
        ListReplyChanges=AsyncMock(return_value=SimpleNamespace(cards_json="{}")),
        DropReplyChanges=AsyncMock(return_value=SimpleNamespace()),
    )
    app.state.records_stub = stub.records
    app.include_router(router)
    return TestClient(app), stub


def test_conversation_api_requires_session_cookie():
    client, stub = conversation_stub()

    response = client.get("/api/conversations")

    assert response.status_code == 401
    stub.ListConversations.assert_not_awaited()


def test_conversation_api_forwards_session_and_supports_crud():
    client, stub = conversation_stub()
    client.cookies.set("session", "user-session")

    created = client.post(
        "/api/conversations",
        json={"title": "Private chat", "user_id": 999},
    )
    listed = client.get("/api/conversations?limit=10&offset=20")
    history = client.get("/api/conversations/11")
    deleted = client.delete("/api/conversations/11")

    assert listed.status_code == 200
    assert listed.json()["pagination"] == {
        "limit": 10,
        "offset": 20,
        "total_count": 35,
    }

    # Verify REST parameters were forwarded to gRPC.
    list_request = stub.ListConversations.await_args.args[0]
    assert list_request.limit == 10
    assert list_request.offset == 20

    assert created.status_code == 201
    assert created.json()["conversation"]["conversation_id"] == 11
    assert listed.json()["conversations"][0]["title"] == "Private chat"
    assert history.json()["messages"][0]["content"] == "Hello"
    assert deleted.json() == {"ok": True}
    for rpc in (
        stub.CreateConversation,
        stub.ListConversations,
        stub.GetConversation,
        stub.DeleteConversation,
    ):
        assert rpc.await_args.kwargs["metadata"] == USER_METADATA
    

def test_invalid_or_foreign_conversation_id_is_not_found():
    client, stub = conversation_stub()
    client.cookies.set("session", "user-session")
    stub.GetConversation.side_effect = grpc.aio.AioRpcError(
        grpc.StatusCode.NOT_FOUND,
        grpc.aio.Metadata(),
        grpc.aio.Metadata(),
    )

    invalid_id = client.get("/api/conversations/0")
    foreign_id = client.get("/api/conversations/12")

    assert invalid_id.status_code == 404
    assert foreign_id.status_code == 404


def test_conversation_pagination_rejects_invalid_parameters():
    client, stub = conversation_stub()
    client.cookies.set("session", "user-session")

    invalid_limit = client.get("/api/conversations?limit=0")
    excessive_limit = client.get("/api/conversations?limit=101")
    negative_offset = client.get("/api/conversations?offset=-1")

    assert invalid_limit.status_code == 422
    assert excessive_limit.status_code == 422
    assert negative_offset.status_code == 422

    # Invalid requests should never reach gRPC.
    stub.ListConversations.assert_not_awaited()


def test_conversation_pagination_uses_defaults():
    client, stub = conversation_stub()
    client.cookies.set("session", "user-session")

    response = client.get("/api/conversations")

    assert response.status_code == 200

    list_request = stub.ListConversations.await_args.args[0]

    assert list_request.limit == 20
    assert list_request.offset == 0



def test_conversation_search_uses_authenticated_grpc_and_returns_chunk_preview():
    client, stub = conversation_stub()
    client.cookies.set("session", "user-session")

    response = client.post(
        "/api/conversations/search",
        json={"query": "deployment instructions", "limit": 7},
    )

    assert response.status_code == 200
    assert response.json()["results"][0]["conversation_id"] == 11
    assert response.json()["results"][0]["excerpt"].startswith("[USER]")
    request = stub.SearchConversations.await_args.args[0]
    assert request.keyword == "deployment instructions"
    assert request.limit == 7
    assert not request.embedding
    assert stub.SearchConversations.await_args.kwargs["metadata"] == USER_METADATA


def test_conversation_search_requires_a_session_and_nonempty_query():
    client, stub = conversation_stub()

    unauthorized = client.post(
        "/api/conversations/search", json={"query": "something"}
    )
    client.cookies.set("session", "user-session")
    empty = client.post("/api/conversations/search", json={"query": "  "})
    too_short = client.post("/api/conversations/search", json={"query": " abc "})
    too_long = client.post(
        "/api/conversations/search", json={"query": "x" * 2001}
    )

    assert unauthorized.status_code == 401
    assert empty.status_code == 422
    assert too_short.status_code == 422
    assert too_long.status_code == 422
    stub.SearchConversations.assert_not_awaited()


def test_drafts_are_listed_apart_from_messages_and_can_be_discarded():
    client, stub = conversation_stub()
    client.cookies.set("session", "user-session")

    history = client.get("/api/conversations/11").json()
    deleted = client.delete("/api/conversations/11/drafts/3")

    assert [m["content"] for m in history["messages"]] == ["Hello"]
    assert history["drafts"] == [{
        "draft_id": 3, "mode": "regenerate", "target_message_id": 6,
        "prompt": "", "content": "Partial", "created_at": "created",
    }]
    assert deleted.json() == {"ok": True}
    request = stub.DeleteStoppedDraft.await_args.args[0]
    assert (request.conversation_id, request.draft_id) == (11, 3)
    assert client.delete("/api/conversations/11/drafts/0").status_code == 404


def test_messages_list_their_attachments():
    from backend.generated import chat_pb2

    client, stub = conversation_stub()
    stub.GetConversation.return_value.messages = [
        chat_pb2.ConversationMessage(
            message_id=5, conversation_id=11, role="user", content="",
            attachments=[
                chat_pb2.AttachmentInfo(id=1, mime="image/png", filename="a.png", size_bytes=10),
                chat_pb2.AttachmentInfo(id=2, mime="image/jpeg", filename="b.jpg", size_bytes=20),
            ],
        ),
        chat_pb2.ConversationMessage(
            message_id=6, conversation_id=11, role="assistant", content="Cats."),
    ]
    client.cookies.set("session", "user-session")

    messages = client.get("/api/conversations/11").json()["messages"]

    assert [m["attachments"] for m in messages] == [
        [
            {"id": 1, "mime": "image/png", "filename": "a.png", "size_bytes": 10,
             "pages": 0},
            {"id": 2, "mime": "image/jpeg", "filename": "b.jpg", "size_bytes": 20,
             "pages": 0},
        ],
        [],
    ]


def test_messages_include_pdf_pages():
    from backend.generated import chat_pb2

    client, stub = conversation_stub()
    stub.GetConversation.return_value.messages = [
        chat_pb2.ConversationMessage(
            message_id=5, conversation_id=11, role="user", content="",
            attachments=[chat_pb2.AttachmentInfo(
                id=3, mime="application/pdf", filename="n.pdf", size_bytes=99, pages=4)],
        ),
    ]
    client.cookies.set("session", "user-session")

    messages = client.get("/api/conversations/11").json()["messages"]

    assert messages[0]["attachments"] == [
        {"id": 3, "mime": "application/pdf", "filename": "n.pdf", "size_bytes": 99,
         "pages": 4},
    ]


def test_messages_include_change_cards_from_records(caplog):
    import json
    import logging

    from backend.generated import chat_pb2

    card = {"tool": "update_note", "result": {"note_id": 3, "status": "📝 Note updated"}}
    client, stub = conversation_stub()
    stub.GetConversation.return_value.messages = [
        chat_pb2.ConversationMessage(message_id=5, role="user", content="Hi"),
        chat_pb2.ConversationMessage(message_id=6, role="assistant", content="Done."),
    ]
    stub.records.ListReplyChanges.return_value = SimpleNamespace(cards_json=json.dumps({
        "6": [card, "not json {secret}", ["no", "dict"], {"tool": 1, "result": {}},
              {"tool": "update_note", "result": "x"}],
    }))
    client.cookies.set("session", "user-session")

    with caplog.at_level(logging.WARNING):
        response = client.get("/api/conversations/11")

    assert response.status_code == 200
    assert [m["change_cards"] for m in response.json()["messages"]] == [[], [card]]
    assert stub.records.ListReplyChanges.await_args.args[0].conversation_id == 11
    assert stub.records.ListReplyChanges.await_args.kwargs["metadata"] == USER_METADATA
    assert "secret" not in caplog.text
    assert "6" in caplog.text


def test_records_down_still_loads_the_conversation_without_cards():
    client, stub = conversation_stub()
    stub.records.ListReplyChanges.side_effect = _unavailable()
    client.cookies.set("session", "user-session")

    response = client.get("/api/conversations/11")

    assert response.status_code == 200
    assert response.json()["messages"][0]["change_cards"] == []


def test_deleting_a_conversation_drops_its_cards():
    client, stub = conversation_stub()
    client.cookies.set("session", "user-session")

    assert client.delete("/api/conversations/11").json() == {"ok": True}

    dropped = stub.records.DropReplyChanges.await_args.args[0]
    assert dropped.conversation_id == 11 and dropped.all


def _unavailable():
    return grpc.aio.AioRpcError(grpc.StatusCode.UNAVAILABLE, grpc.aio.Metadata(),
                                grpc.aio.Metadata())


def test_another_users_conversation_lists_no_cards():
    client, stub = conversation_stub()
    stub.GetConversation.side_effect = _not_found()
    client.cookies.set("session", "user-session")

    response = client.get("/api/conversations/11")

    assert response.status_code == 404
    assert "change_cards" not in response.text


def _not_found():
    class NotFound(grpc.aio.AioRpcError):
        def __init__(self):
            pass

        def code(self):
            return grpc.StatusCode.NOT_FOUND

        def details(self):
            return "Conversation not found."

    return NotFound()


# ---------- Waiting cards sent with the conversation ----------
_DRAFT = {
    "proposal_id": "p1", "type": "tracker", "action": "create", "record_id": None,
    "fields": {"category": "food", "event_date": "2026-12-01", "note": "lunch",
               "amounts": [{"unit": "npr", "amount_x100": 45050}]},
    "before": None, "unchanged": False,
}


def _with_waiting_cards(monkeypatch, pending):
    client, stub = conversation_stub()
    client.cookies.set("session", "user-session")
    stub.ListClearCards = AsyncMock(return_value=chat_pb2.ListClearCardsResponse(
        cards=[chat_pb2.ClearCard(action="clear_trackers", scope="food")]))
    stub.records.ListTrackerRecords = AsyncMock(
        return_value=records_pb2.TrackerRecords(total=3))
    monkeypatch.setattr(proposals, "list_pending", pending)
    return client, stub


def test_the_conversation_brings_its_waiting_cards(monkeypatch):
    pending = AsyncMock(return_value=[_DRAFT])
    client, _ = _with_waiting_cards(monkeypatch, pending)

    found = client.get("/api/conversations/11").json()

    assert found["clear_cards"] == [{"action": "clear_trackers", "scope": "food", "count": 3}]
    assert found["record_proposals"]["journal"] == found["record_proposals"]["books"] == []
    [card] = found["record_proposals"]["trackers"]
    assert card["proposal_id"] == "p1"
    assert card["amounts"] == [{"unit": "npr", "amount": 450.5}]
    who, conversation_id = pending.await_args.args
    assert (who.user_id, conversation_id) == (FakeAuth().user_id, 11)


def test_cards_that_cannot_be_read_are_null_and_the_conversation_loads(monkeypatch, caplog):
    client, stub = _with_waiting_cards(
        monkeypatch, AsyncMock(side_effect=RuntimeError("SECRET-MARKER")))
    found = client.get("/api/conversations/11")
    assert found.status_code == 200 and found.json()["messages"][0]["content"] == "Hello"
    # null, not empty: the browser then asks for them on their own.
    assert found.json()["record_proposals"] is None
    assert len(found.json()["clear_cards"]) == 1  # one failing keeps the other
    assert "SECRET-MARKER" not in caplog.text

    stub.ListClearCards.side_effect = _unavailable()
    assert client.get("/api/conversations/11").json()["clear_cards"] is None


def test_slow_cards_do_not_hold_up_the_conversation(monkeypatch):
    async def slow(who, conversation_id):
        await asyncio.sleep(30)

    monkeypatch.setattr(conversations, "_CARDS_TIMEOUT_SECONDS", 0.05)
    client, _ = _with_waiting_cards(monkeypatch, slow)
    found = client.get("/api/conversations/11")
    assert found.status_code == 200 and found.json()["record_proposals"] is None


def test_a_missing_conversation_reads_no_cards(monkeypatch):
    pending = AsyncMock(return_value=[])
    client, stub = _with_waiting_cards(monkeypatch, pending)
    stub.GetConversation.side_effect = _not_found()
    assert client.get("/api/conversations/11").status_code == 404
    pending.assert_not_awaited()
    stub.ListClearCards.assert_not_awaited()
