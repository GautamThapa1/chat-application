"""Books read, behind RECORDS_BOOKS_ENABLED (Task 8)."""

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import books, normalize, server, store, types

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
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    assert "book" not in types.enabled_types()
    with pytest.raises(books.TurnedOff):
        books.create(7, DUNE, "k1")

    async def scenario(stub, meta):
        for call in (stub.ListBooks(records_pb2.ListBooksRequest(), metadata=meta(7)),
                     stub.DeleteBook(records_pb2.DeleteBookRequest(id=1, key="k"),
                                     metadata=meta(7)),
                     stub.UpdateBook(records_pb2.UpdateBookRequest(id=1, key="k"),
                                     metadata=meta(7)),
                     stub.GetBook(records_pb2.GetBookRequest(id=1), metadata=meta(7))):
            with pytest.raises(grpc.aio.AioRpcError) as refused:
                await call
            assert refused.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            assert refused.value.details() == "Books are turned off."

    run_records(scenario)


def test_list_record_types_offers_books_only_when_enabled(monkeypatch):
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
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
        books.delete(8, book["id"], book["version"], "k2")
    books.delete(7, book["id"], book["version"], "k3")
    assert books.list_books(7) == ([], 0)


def test_update_book_checks_the_version(records_db, on):
    book = books.create(7, DUNE, "k1")
    edited = books.update(7, book["id"], {**DUNE, "rating": 5}, book["version"], "k2")
    assert edited["rating"] == 5 and edited["version"] != book["version"]
    # The same edit again (a retry from a stale tab) succeeds as it is.
    assert books.update(7, book["id"], {**DUNE, "rating": 5}, book["version"], "k3") == edited
    with pytest.raises(store.StaleVersion):
        books.update(7, book["id"], {**DUNE, "rating": 0}, book["version"], "k4")
    back = books.update(7, book["id"], {**DUNE, "rating": 0}, edited["version"], "k5")
    assert back["rating"] == 0
    with pytest.raises(store.NotFound):
        books.update(8, book["id"], DUNE, back["version"], "k6")  # another user's


def test_update_book_refuses_a_future_date(records_db, on):
    book = books.create(7, DUNE, "k1")
    with pytest.raises(store.InvalidInput):
        books.update(7, book["id"], {**DUNE, "finished_on": "2999-01-01"}, book["version"],
                     "k2", "UTC")


def test_delete_book_checks_the_version(records_db, on):
    book = books.create(7, DUNE, "k1")
    edited = books.update(7, book["id"], {**DUNE, "title": "Dune Messiah"}, book["version"],
                          "k2")
    with pytest.raises(store.StaleVersion):
        books.delete(7, book["id"], book["version"], "k3")
    assert books.delete(7, book["id"], edited["version"], "k4") == {"deleted": book["id"]}


def test_update_book_over_rpc(records_db, run_records, on):
    book = books.create(7, DUNE, "k1")

    async def scenario(stub, meta):
        listed = (await stub.ListBooks(records_pb2.ListBooksRequest(), metadata=meta(7))).books
        assert listed[0].version == book["version"]
        saved = await stub.UpdateBook(records_pb2.UpdateBookRequest(
            id=book["id"], version=book["version"], key="k2",
            fields=records_pb2.BookFields(title="Dune", author="", finished_on="2026-12-10",
                                          rating=3)), metadata=meta(7))
        assert saved.fields.rating == 3 and saved.version != book["version"]
        with pytest.raises(grpc.aio.AioRpcError) as stale:
            await stub.DeleteBook(records_pb2.DeleteBookRequest(
                id=book["id"], version=book["version"], key="k3"), metadata=meta(7))
        assert stale.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        await stub.DeleteBook(records_pb2.DeleteBookRequest(
            id=book["id"], version=saved.version, key="k4"), metadata=meta(7))

    run_records(scenario)


def test_a_book_answer_stored_before_versions_still_reads():
    # Retry answers last 7 days; ones stored before books had a version lack it.
    old = {"id": 1, "conversation_id": None, "created_at": 1765756800, **DUNE}
    assert server._book(old).version == books.version_of(old)


def test_get_book_over_rpc(records_db, run_records, on):
    book = books.create(7, DUNE, "k1")

    async def scenario(stub, meta):
        found = await stub.GetBook(records_pb2.GetBookRequest(id=book["id"]), metadata=meta(7))
        assert (found.fields.title, found.version) == ("Dune", book["version"])
        with pytest.raises(grpc.aio.AioRpcError) as other:
            await stub.GetBook(records_pb2.GetBookRequest(id=book["id"]), metadata=meta(8))
        assert other.value.code() == grpc.StatusCode.NOT_FOUND

    run_records(scenario)

