"""Which journal entries and books a message saved: Regenerate asks, so a
reworded draft of a saved entry is not offered again."""

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import books, journal, store
from tests.records.test_books import DUNE, on  # noqa: F401
from tests.records.test_records_journal import ENTRY

CHAT, SOURCE = 3, "a" * 64


def test_journal_entries_saved_from_a_message(records_db):
    saved = journal.create(7, ENTRY, "k1", CHAT, source_hash=SOURCE)
    journal.create(7, {**ENTRY, "title": "Other"}, "k2", CHAT, source_hash="b" * 64)
    journal.create(8, ENTRY, "k3", CHAT, source_hash=SOURCE)  # another user
    assert journal.saved_from(7, CHAT, SOURCE) == [saved["id"]]
    assert journal.saved_from(7, CHAT + 1, SOURCE) == []
    assert journal.saved_from(7, CHAT, "") == []  # no source: nothing matches


def test_books_saved_from_a_message(records_db, on):
    saved = books.create(7, DUNE, "k1", CHAT, source_hash=SOURCE)
    assert books.saved_from(7, CHAT, SOURCE) == [saved["id"]]
    books.delete(7, saved["id"], saved["version"], "k2")
    assert books.saved_from(7, CHAT, SOURCE) == []  # deleted: may be offered again


def test_saved_from_message_over_rpc(records_db, run_records, on):
    entry = journal.create(7, ENTRY, "k1", CHAT, source_hash=SOURCE)

    async def scenario(stub, meta):
        made = await stub.CreateBook(records_pb2.CreateBookRequest(
            fields=records_pb2.BookFields(**DUNE), key="k2", conversation_id=CHAT,
            source_hash=SOURCE), metadata=meta(7))
        for type_name, expected in (("journal", [entry["id"]]), ("book", [made.id])):
            found = await stub.SavedFromMessage(records_pb2.SavedFromMessageRequest(
                type=type_name, conversation_id=CHAT, source_hash=SOURCE), metadata=meta(7))
            assert list(found.ids) == expected
        with pytest.raises(grpc.aio.AioRpcError) as bad:
            await stub.SavedFromMessage(records_pb2.SavedFromMessageRequest(
                type="tracker", conversation_id=CHAT, source_hash=SOURCE), metadata=meta(7))
        assert bad.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    run_records(scenario)


def test_an_old_database_gains_the_source_column(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "records-test-key")
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "old.db"))
    conn = store.get_connection()
    with conn:
        conn.execute("""CREATE TABLE journal_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            title TEXT NOT NULL, content TEXT NOT NULL, event_date TEXT NOT NULL,
            category TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '[]',
            conversation_id INTEGER, created_at INTEGER NOT NULL)""")
        conn.execute("""INSERT INTO journal_entries (user_id, title, content, event_date,
            category, conversation_id, created_at)
            VALUES (7, 'Kept', 'Old row.', '2026-12-01', 'personal', 3, 1)""")
        conn.execute("""CREATE TABLE books (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            title TEXT NOT NULL, author TEXT NOT NULL DEFAULT '', finished_on TEXT NOT NULL,
            rating INTEGER NOT NULL DEFAULT 0, conversation_id INTEGER,
            created_at INTEGER NOT NULL)""")
    conn.close()
    store.init_db()
    store.init_db()  # a second start changes nothing
    assert journal.saved_from(7, 3, "") == []
    [kept] = journal.get_entries(7, [1])
    assert kept["title"] == "Kept"
    assert journal.create(7, ENTRY, "k1", 3, source_hash=SOURCE)["id"] == 2
