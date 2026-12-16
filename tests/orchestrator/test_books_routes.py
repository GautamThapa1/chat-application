"""The sidebar's books routes (Task 8)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.generated import records_pb2
from backend.orchestrator import books
import grpc

from tests.orchestrator.fake_auth import FakeAuth, rpc_error

BOOK = records_pb2.Book(id=4, fields=records_pb2.BookFields(
    title="Dune", author="Frank Herbert", finished_on="2026-12-10", rating=5),
    version="v4")


def client(types=("journal", "tracker", "book")):
    stub = SimpleNamespace(
        ListRecordTypes=AsyncMock(return_value=records_pb2.RecordTypes(
            types=[records_pb2.RecordType(name=name) for name in types])),
        ListBooks=AsyncMock(return_value=records_pb2.Books(books=[BOOK], total=1)),
        DeleteBook=AsyncMock(return_value=records_pb2.Deleted(count=1)),
        UpdateBook=AsyncMock(return_value=BOOK),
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
         "rating": 5, "version": "v4"}]}
    assert dict(stub.ListBooks.await_args.kwargs["metadata"])["x-user-id"] == "7"


def test_switched_off_books_say_so_without_listing():
    api, stub = client(types=("journal", "tracker"))
    assert api.get("/api/books").json() == {"enabled": False, "books": [], "total": 0}
    stub.ListBooks.assert_not_awaited()


def test_delete_book():
    api, stub = client()
    assert api.delete("/api/books/4").status_code == 422  # the version is required
    assert api.delete("/api/books/4?version=v4").json() == {"deleted": 4}
    request = stub.DeleteBook.await_args.args[0]
    assert (request.id, request.version) == (4, "v4") and request.key.startswith("sidebar:")


EDIT = {"fields": {"title": "Dune", "author": "", "finished_on": "2026-12-10", "rating": 0},
        "version": "v4"}


def test_edit_book_sends_the_version():
    api, stub = client()
    assert api.put("/api/books/4", json=EDIT).json()["version"] == "v4"
    request = stub.UpdateBook.await_args.args[0]
    assert (request.id, request.version, request.fields.rating) == (4, "v4", 0)
    assert request.fields.author == "" and request.key.startswith("sidebar:")


def test_stale_book_edit_is_409():
    api, stub = client()
    stub.UpdateBook.side_effect = rpc_error(grpc.StatusCode.FAILED_PRECONDITION, "changed")
    answer = api.put("/api/books/4", json=EDIT)
    assert answer.status_code == 409 and answer.json()["detail"] == "changed"


def test_book_edit_is_checked_at_the_edge():
    api, stub = client()
    bad = {**EDIT, "fields": {**EDIT["fields"], "rating": 6}}
    assert api.put("/api/books/4", json=bad).status_code == 422
    stub.UpdateBook.assert_not_awaited()


def test_book_author_limit_matches_records():
    api, stub = client()
    long = {**EDIT, "fields": {**EDIT["fields"], "author": "a" * 121}}
    assert api.put("/api/books/4", json=long).status_code == 422
    stub.UpdateBook.assert_not_awaited()


def test_book_writes_while_off_are_409():
    api, stub = client()
    off = rpc_error(grpc.StatusCode.FAILED_PRECONDITION, "Books are turned off.")
    stub.UpdateBook.side_effect = off
    stub.DeleteBook.side_effect = off
    for answer in (api.put("/api/books/4", json=EDIT), api.delete("/api/books/4?version=v4")):
        assert answer.status_code == 409 and answer.json()["detail"] == "Books are turned off."
