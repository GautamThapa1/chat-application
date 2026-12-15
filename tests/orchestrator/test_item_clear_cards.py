"""Delete cards for notes, memories and tasks (plan 2b, task 5): chat keeps the
card, records does the delete, against live chat and records servers."""

import contextlib
import socket

import grpc
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.chat import checkpoint_store, clear_cards, db
from backend.chat.chat_service import create_server
from backend.chat.grpc_test_support import ThreadedServer, make_user
from backend.generated import chat_pb2_grpc, records_pb2_grpc
from backend.orchestrator import clear_cards as clear_routes
from backend.records import items
from backend.records import tasks as record_tasks
from tests.orchestrator.fake_auth import FakeAuth


@pytest.fixture
def api(tmp_path, monkeypatch, records_runtime):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "chat.db"))
    db.init_db()
    user_id = make_user("cards_user", "x")
    conversation = db.create_conversation(user_id, "Chat")["id"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = ThreadedServer(lambda: create_server(port=port, host="127.0.0.1"))

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as chat, \
                grpc.aio.insecure_channel(f"127.0.0.1:{records_runtime.port}") as records:
            app.state.grpc_stub = chat_pb2_grpc.ChatServiceStub(chat)
            app.state.records_stub = records_pb2_grpc.RecordsServiceStub(records)
            yield

    app = FastAPI(lifespan=lifespan)
    app.state.auth_stub = FakeAuth(user_id=user_id)
    app.include_router(clear_routes.router)
    with TestClient(app) as client:
        client.cookies.set("session", "s")
        yield client, user_id, conversation
    server.stop()


def test_item_cards_are_listed_from_records(api):
    client, user_id, conversation = api
    note = items.save("note", user_id, "Packing list", "socks", "k1")
    items.save("note", user_id, "Other", "x", "k2")
    record_tasks.create(user_id, "Call", "", "UTC", "t1")
    clear_cards.request(user_id, conversation, "delete_note", str(note["id"]))
    clear_cards.request(user_id, conversation, "delete_memory", "999")  # gone: dropped
    clear_cards.request(user_id, conversation, "clear_notes")
    clear_cards.request(user_id, conversation, "clear_tasks")

    cards = client.get(f"/api/conversations/{conversation}/clear-cards").json()["cards"]
    assert sorted(cards, key=lambda c: c["action"]) == [
        {"action": "clear_notes", "scope": "", "count": 2},
        {"action": "clear_tasks", "scope": "", "count": 1},
        {"action": "delete_note", "scope": str(note["id"]), "count": 1,
         "title": "Packing list"}]


def test_deleting_a_note_forgets_unparked_checkpoints(api, monkeypatch):
    client, user_id, conversation = api
    forgotten = []
    real = checkpoint_store.forget_unparked
    monkeypatch.setattr(checkpoint_store, "forget_unparked",
                        lambda conn, user: forgotten.append(user) or real(conn, user))
    note = items.save("note", user_id, "Packing list", "socks", "k1")
    clear_cards.request(user_id, conversation, "delete_note", str(note["id"]))

    done = client.post(f"/api/conversations/{conversation}/clear-cards/delete_note/confirm"
                       f"?scope={note['id']}")
    assert done.json() == {"action": "delete_note", "scope": str(note["id"]),
                           "deleted_count": 1}
    assert items.get("note", user_id, note["id"]) is None
    assert forgotten == [user_id]
    again = client.post(f"/api/conversations/{conversation}/clear-cards/delete_note/confirm"
                        f"?scope={note['id']}")
    assert again.status_code == 404  # single use


def test_delete_card_retry_deletes_once(api, monkeypatch):
    client, user_id, conversation = api
    items.save("note", user_id, "A", "a", "k1")
    items.save("note", user_id, "B", "b", "k2")
    clear_cards.request(user_id, conversation, "clear_notes")

    # Chat fails to use the card up after records cleared: the user retries.
    real = db._consume_confirmation
    failures = []

    def fail_once(*args, **kwargs):
        if not failures:
            failures.append(1)
            raise RuntimeError("chat went away")
        return real(*args, **kwargs)

    monkeypatch.setattr(db, "_consume_confirmation", fail_once)
    url = f"/api/conversations/{conversation}/clear-cards/clear_notes/confirm"
    assert client.post(url).status_code == 503
    assert items.list_page("note", user_id)[1] == 0

    items.save("note", user_id, "Written since", "c", "k3")
    retried = client.post(url)
    assert retried.json() == {"action": "clear_notes", "scope": "", "deleted_count": 2}
    assert [n["title"] for n in items.list_page("note", user_id)[0]] == ["Written since"]
    assert client.post(url).status_code == 404  # now used up


def test_tasks_and_memories_cards(api):
    client, user_id, conversation = api
    task = record_tasks.create(user_id, "Call", "", "UTC", "t1")
    items.save("memory", user_id, "Diet", "veg", "m1")
    clear_cards.request(user_id, conversation, "delete_task", str(task["id"]))
    clear_cards.request(user_id, conversation, "clear_memories")
    base = f"/api/conversations/{conversation}/clear-cards"
    assert client.post(f"{base}/delete_task/confirm?scope={task['id']}").json()[
        "deleted_count"] == 1
    assert record_tasks.get(user_id, task["id"]) is None
    assert client.post(f"{base}/clear_memories/confirm").json()["deleted_count"] == 1
    assert items.list_page("memory", user_id)[1] == 0
