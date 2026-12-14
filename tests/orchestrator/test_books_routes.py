"""The sidebar's books routes (Task 8)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.generated import records_pb2
from backend.orchestrator import books
from tests.orchestrator.fake_auth import FakeAuth

BOOK = records_pb2.Book(id=4, fields=records_pb2.BookFields(
    title="Dune", author="Frank Herbert", finished_on="2026-12-10", rating=5))


def client(types=("journal", "tracker", "book")):
    stub = SimpleNamespace(
        ListRecordTypes=AsyncMock(return_value=records_pb2.RecordTypes(
            types=[records_pb2.RecordType(name=name) for name in types])),
        ListBooks=AsyncMock(return_value=records_pb2.Books(books=[BOOK], total=1)),
        DeleteBook=AsyncMock(return_value=records_pb2.Deleted(count=1)),
    )
    app = FastAPI()
    app.state.records_stub = stub
    app.state.auth_stub = FakeAuth(user_id=7, timezone="UTC")
    app.include_router(books.router)
    api = TestClient(app)
    api.cookies.set("session", "token")
    return api, stub


def test_books_are_listed_for_the_user():
    api, stub = client()
    assert api.get("/api/books").json() == {"enabled": True, "total": 1, "books": [
        {"id": 4, "title": "Dune", "author": "Frank Herbert", "finished_on": "2026-12-10",
         "rating": 5}]}
    assert dict(stub.ListBooks.await_args.kwargs["metadata"])["x-user-id"] == "7"


def test_switched_off_books_say_so_without_listing():
    api, stub = client(types=("journal", "tracker"))
    assert api.get("/api/books").json() == {"enabled": False, "books": [], "total": 0}
    stub.ListBooks.assert_not_awaited()


def test_delete_book():
    api, stub = client()
    assert api.delete("/api/books/4").json() == {"deleted": 4}
    request = stub.DeleteBook.await_args.args[0]
    assert request.id == 4 and request.key.startswith("sidebar:")
