"""Books read, behind RECORDS_BOOKS_ENABLED (Task 8)."""

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import books, normalize, store, types

DUNE = {"title": "Dune", "author": "Frank Herbert", "finished_on": "2026-12-10", "rating": 0}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "1")


def test_books_are_listed_newest_first(records_db, on):
    books.create(7, DUNE, "k1")
    books.create(7, {**DUNE, "title": "Emma", "finished_on": "2026-12-01"}, "k2")
    books.create(8, {**DUNE, "title": "Other user"}, "k3")
    found, total = books.list_books(7)
    assert [b["title"] for b in found] == ["Dune", "Emma"] and total == 2
    assert books.create(7, DUNE, "k1")["id"] == found[0]["id"]  # a retry saves once
    assert books.list_books(7)[1] == 2


def test_books_refused_when_switched_off(records_db, run_records, monkeypatch):
    monkeypatch.delenv("RECORDS_BOOKS_ENABLED", raising=False)
    assert "book" not in types.enabled_types()
    with pytest.raises(books.TurnedOff):
        books.create(7, DUNE, "k1")

    async def scenario(stub, meta):
        for call in (stub.ListBooks(records_pb2.ListBooksRequest(), metadata=meta(7)),
                     stub.DeleteBook(records_pb2.DeleteBookRequest(id=1, key="k"),
                                     metadata=meta(7))):
            with pytest.raises(grpc.aio.AioRpcError) as refused:
                await call
            assert refused.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            assert refused.value.details() == "Books are turned off."

    run_records(scenario)


def test_list_record_types_offers_books_only_when_enabled(monkeypatch):
    monkeypatch.delenv("RECORDS_BOOKS_ENABLED", raising=False)
    assert [t["name"] for t in types.describe()] == ["journal", "tracker"]
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "1")
    assert [t["name"] for t in types.describe()] == ["journal", "tracker", "book"]


def test_normalize_book(on, monkeypatch):
    from datetime import date
    monkeypatch.setattr(books.dates, "today", lambda tz: date(2026, 12, 11))
    fields = normalize.normalize("book", "create", {
        "title": " Dune ", "author": "Frank Herbert", "date": "yesterday"}, "", "UTC")
    assert fields == DUNE
    with pytest.raises(store.InvalidInput):
        normalize.normalize("book", "create", {"title": "Dune", "rating": 9}, "", "UTC")


def test_delete_book(records_db, on):
    book = books.create(7, DUNE, "k1")
    with pytest.raises(store.NotFound):
        books.delete(8, book["id"], "k2")
    books.delete(7, book["id"], "k3")
    assert books.list_books(7) == ([], 0)
