"""Journal entries in records: store rules and RPCs."""

from datetime import date

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import journal, search, store
from tests.records.conftest import code_of

ENTRY = {"title": "Proposal done", "content": "Sent it to the client.",
         "event_date": "2026-12-04", "category": "work", "tags": ["Client", "client", "x"]}
USER, OTHER = 7, 8


def add(user=USER, key=None, **changes):
    add.n = getattr(add, "n", 0) + 1
    return journal.create(user, {**ENTRY, **changes}, key or f"k{add.n}")


def test_create_and_get(records_db):
    entry = add()
    assert entry["tags"] == ["client", "x"] and entry["version"]
    assert journal.get_entries(USER, [entry["id"]]) == [entry]
    assert journal.get_entries(OTHER, [entry["id"]]) == []


def test_a_retried_create_saves_once(records_db):
    first = add(key="same")
    again = add(key="same")
    assert again == first and journal.list_page(USER)[1] == 1


@pytest.mark.parametrize("change", [
    {"title": " "}, {"content": ""}, {"event_date": "2026-13-01"}, {"category": "fun"},
    {"tags": "x"},
])
def test_bad_fields_are_refused(change):
    with pytest.raises(store.InvalidInput):
        journal.validate_fields({**ENTRY, **change})


def test_a_future_date_is_refused_in_the_users_timezone():
    with pytest.raises(store.InvalidInput, match="future"):
        journal.validate_fields({**ENTRY, "event_date": "2999-01-01"}, "Asia/Kathmandu")


def test_search_by_date_and_category(records_db):
    a = add(event_date="2026-12-01")["id"]
    b = add(event_date="2026-12-03", category="personal")["id"]
    add(user=OTHER)
    assert journal.search_ids(USER, date(2026, 12, 1), date(2026, 12, 3)) == [b, a]
    assert journal.search_ids(USER, None, None, "personal") == [b]


def test_journal_topic_search_keeps_unindexed_entries(records_db):
    run = add(title="Morning run", content="Ran by the river.")
    other = add(title="Groceries", content="Bought rice.")
    plain = add(title="Evening", content="Quiet night.")
    for entry, vector in ((run, [1.0, 0.0]), (other, [0.0, 1.0])):
        assert journal.upsert_vector(USER, entry["id"], search.content_hash(
            entry["title"], entry["content"]), "m", vector)
    found = journal.search_ids(USER, None, None, topic="jogging", topic_vector=[1.0, 0.1],
                               model="m")
    assert found[0] == run["id"] and plain["id"] in found
    assert found.index(plain["id"]) > found.index(run["id"])


def test_a_stale_vector_is_not_stored(records_db):
    entry = add()
    assert not journal.upsert_vector(USER, entry["id"], "old-hash", "m", [1.0])


def test_tags_count_for_topic(records_db):
    entry = add(title="Day", content="Nothing much.", tags=["hiking"])
    assert journal.search_ids(USER, None, None, topic="hiking") == [entry["id"]]


def test_edit_changes_the_version_and_a_retry_is_accepted(records_db):
    entry = add()
    changed = journal.update(USER, entry["id"], {**ENTRY, "content": "New"},
                             entry["version"], "u1")
    assert changed["version"] != entry["version"]
    assert journal.update(USER, entry["id"], {**ENTRY, "content": "New"},
                          entry["version"], "u2")["content"] == "New"  # already applied


def test_stale_and_missing_entries_are_refused(records_db):
    entry = add()
    journal.update(USER, entry["id"], {**ENTRY, "content": "A"}, entry["version"], "u1")
    with pytest.raises(store.StaleVersion):
        journal.update(USER, entry["id"], {**ENTRY, "content": "B"}, entry["version"], "u2")
    with pytest.raises(store.StaleVersion):
        journal.delete(USER, entry["id"], entry["version"], "d1")
    with pytest.raises(store.NotFound):
        journal.delete(OTHER, entry["id"], entry["version"], "d2")


def test_clear_deletes_only_the_users_entries(records_db):
    add()
    add()
    theirs = add(user=OTHER)
    assert journal.clear(USER, "c1") == {"deleted_count": 2}
    assert journal.get_entries(OTHER, [theirs["id"]])


# ---- RPCs ------------------------------------------------------------------
def fields(**changes):
    return records_pb2.JournalFields(**{**ENTRY, "tags": ["client"], **changes})


def test_stale_version_is_failed_precondition(run_records):
    async def scenario(stub, meta):
        entry = await stub.CreateJournalEntry(records_pb2.CreateJournalEntryRequest(
            fields=fields(), key="c1", conversation_id=3), metadata=meta(USER))
        assert entry.conversation_id == 3
        await stub.UpdateJournalEntry(records_pb2.UpdateJournalEntryRequest(
            id=entry.id, fields=fields(content="A"), version=entry.version, key="u1"),
            metadata=meta(USER))
        stale = stub.UpdateJournalEntry(records_pb2.UpdateJournalEntryRequest(
            id=entry.id, fields=fields(content="B"), version=entry.version, key="u2"),
            metadata=meta(USER))
        try:
            await stale
        except grpc.aio.AioRpcError as exc:
            assert exc.code() == grpc.StatusCode.FAILED_PRECONDITION
            assert exc.details() == journal.STALE_ENTRY
        else:
            raise AssertionError("not refused")
        assert await code_of(stub.DeleteJournalEntry(records_pb2.DeleteRequest(
            id=entry.id, version=entry.version, key="d1"), metadata=meta(USER))) \
            == grpc.StatusCode.FAILED_PRECONDITION
        assert await code_of(stub.DeleteJournalEntry(records_pb2.DeleteRequest(
            id=entry.id, version="v", key="d2"), metadata=meta(OTHER))) \
            == grpc.StatusCode.NOT_FOUND
    run_records(scenario)


def test_rpcs_list_search_and_reject_bad_input(run_records):
    async def scenario(stub, meta):
        for n, day in enumerate(("2026-12-01", "2026-12-03")):
            await stub.CreateJournalEntry(records_pb2.CreateJournalEntryRequest(
                fields=fields(event_date=day), key=f"c{n}"), metadata=meta(USER))
        listed = await stub.ListJournalEntries(records_pb2.Page(limit=1), metadata=meta(USER))
        assert listed.total == 2 and listed.entries[0].fields.event_date == "2026-12-03"
        found = await stub.SearchJournal(records_pb2.SearchJournalRequest(
            start="2026-12-02"), metadata=meta(USER))
        assert len(found.ids) == 1
        assert await code_of(stub.CreateJournalEntry(records_pb2.CreateJournalEntryRequest(
            fields=fields(event_date="2999-01-01"), key="f"), metadata=meta(USER))) \
            == grpc.StatusCode.INVALID_ARGUMENT
        assert await code_of(stub.ListJournalEntries(records_pb2.Page(limit=500),
                                                     metadata=meta(USER))) \
            == grpc.StatusCode.INVALID_ARGUMENT
        empty = await stub.ListJournalEntries(records_pb2.Page(), metadata=meta(OTHER))
        assert empty.total == 0
    run_records(scenario)


def test_vectors_needed_lists_entries_without_a_current_vector(records_db):
    done = add(title="Indexed")
    todo = add(title="Not yet")
    journal.upsert_vector(USER, done["id"], search.content_hash("Indexed", done["content"]),
                          "m", [1.0])
    assert [j["entry_id"] for j in journal.vectors_needed("m")] == [todo["id"]]
    assert len(journal.vectors_needed("other-model")) == 2


def test_vectors_needed_is_token_only(run_records):
    async def scenario(stub, meta):
        assert await code_of(stub.JournalVectorsNeeded(
            records_pb2.VectorsNeededRequest(model="m"), metadata=meta(1)[:1])) \
            == grpc.StatusCode.OK
    run_records(scenario)
