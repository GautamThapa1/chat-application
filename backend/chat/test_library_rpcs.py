"""The sidebar library RPCs: list notes, journal entries and tracker records,
and edit or delete an entry or record the user opened."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import grpc
import pytest

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2
from backend.chat import db, journal, trackers
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401


def _entry(user_id, title, event_date, category="personal", tags=()):
    return journal._write(lambda conn: journal.save_entry(conn, user_id, {
        "title": title, "content": f"About {title}.", "event_date": event_date,
        "category": category, "tags": list(tags),
    }))


def _record(user_id, chat, event_date, amounts, category="workout"):
    draft = trackers.create_draft(user_id, chat, "create", {
        "category": category, "event_date": event_date, "note": "",
        "amounts": [{"unit": unit, "amount_x100": round(value * 100)}
                    for unit, value in amounts],
    })
    return trackers.confirm_draft(user_id, draft["draft_id"])["record_id"]


def _abort_code(call, request, metadata):
    with pytest.raises(grpc.RpcError) as error:
        call(request, metadata=metadata)
    return error.value.code()


def test_list_notes_pages_newest_first(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    for title in ("one", "two", "three"):
        db.save_note(user_id, title, f"{title} text")

    first = stub.ListNotes(chat_pb2.ListNotesRequest(limit=2), metadata=metadata)
    rest = stub.ListNotes(chat_pb2.ListNotesRequest(limit=2, offset=2), metadata=metadata)

    assert [n.title for n in first.notes] == ["three", "two"]
    assert first.total_count == 3
    assert [n.title for n in rest.notes] == ["one"]


def test_list_journal_entries_orders_by_event_date(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    _entry(user_id, "Early", "2026-12-01", tags=["walk"])
    _entry(user_id, "Late", "2026-12-05", category="work")

    listed = stub.ListJournalEntries(chat_pb2.ListJournalEntriesRequest(), metadata=metadata)

    assert [e.fields.title for e in listed.entries] == ["Late", "Early"]
    assert listed.entries[0].fields.category == "work"
    assert list(listed.entries[1].fields.tags) == ["walk"]
    assert listed.total_count == 2
    assert all(e.version for e in listed.entries)


def test_list_journal_entries_rejects_bad_limit(grpc_runtime):
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    code = _abort_code(stub.ListJournalEntries,
                       chat_pb2.ListJournalEntriesRequest(limit=101), metadata)
    assert code == grpc.StatusCode.INVALID_ARGUMENT


def test_list_tracker_records_with_month_totals(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    db.set_user_timezone(user_id, "Asia/Kathmandu")
    today = datetime.now(ZoneInfo("Asia/Kathmandu")).date()
    first = today.replace(day=1)
    _record(user_id, chat, first.isoformat(), [("km", 5), ("min", 28)])
    _record(user_id, chat, today.isoformat(), [("km", 3)])
    _record(user_id, chat, (first - timedelta(days=1)).isoformat(), [("money", 450)],
            category="food")

    listed = stub.ListTrackerRecords(chat_pb2.ListTrackerRecordsRequest(), metadata=metadata)

    assert len(listed.records) == 3
    assert listed.records[-1].fields.category == "food"  # oldest last
    assert listed.month == today.strftime("%Y-%m")
    assert [(a.unit, a.amount) for a in listed.month_totals] == [("km", 8.0), ("min", 28.0)]
    assert all(r.version for r in listed.records)


def test_list_rpcs_only_return_own_rows(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("someone_else", "correct-horse")
    other_chat = db.create_conversation(other, "B")["id"]
    db.save_note(other, "theirs", "secret")
    entry_id = _entry(other, "Theirs", "2026-12-01")
    record_id = _record(other, other_chat, "2026-12-01", [("km", 1)])

    assert list(stub.ListNotes(chat_pb2.ListNotesRequest(), metadata=metadata).notes) == []
    assert list(stub.ListJournalEntries(
        chat_pb2.ListJournalEntriesRequest(), metadata=metadata).entries) == []
    assert list(stub.ListTrackerRecords(
        chat_pb2.ListTrackerRecordsRequest(), metadata=metadata).records) == []

    entry = journal.get_entry(other, entry_id)
    record = trackers.get_record(other, record_id)
    fields = chat_pb2.JournalFields(title="Mine now", content="x", event_date="2026-12-01",
                                    category="work")
    calls = [
        (stub.UpdateJournalEntry, chat_pb2.UpdateJournalEntryRequest(
            entry_id=entry_id, fields=fields, version=journal.entry_version(entry))),
        (stub.DeleteJournalEntry, chat_pb2.DeleteJournalEntryRequest(
            entry_id=entry_id, version=journal.entry_version(entry))),
        (stub.UpdateTrackerRecord, chat_pb2.UpdateTrackerRecordRequest(
            record_id=record_id, version=trackers.version_of(record),
            fields=chat_pb2.TrackerFields(category="food", event_date="2026-12-01",
                                          amounts=[chat_pb2.TrackerAmount(unit="km", amount=2)]))),
        (stub.DeleteTrackerRecord, chat_pb2.DeleteTrackerRecordRequest(
            record_id=record_id, version=trackers.version_of(record))),
    ]
    for call, request in calls:
        assert _abort_code(call, request, metadata) == grpc.StatusCode.NOT_FOUND
    assert journal.get_entry(other, entry_id)["title"] == "Theirs"
    assert trackers.get_record(other, record_id) is not None


# --------------------------------------------------------------------------- #
# Journal edits and deletes
# --------------------------------------------------------------------------- #
def _journal_fields(**changes):
    values = {"title": "Edited", "content": "New text.", "event_date": "2026-12-02",
              "category": "work", "tags": ["calm"], **changes}
    return chat_pb2.JournalFields(**values)


def test_update_journal_entry_with_current_version(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    entry_id = _entry(user_id, "Walk", "2026-12-01")
    version = journal.entry_version(journal.get_entry(user_id, entry_id))

    updated = stub.UpdateJournalEntry(chat_pb2.UpdateJournalEntryRequest(
        entry_id=entry_id, fields=_journal_fields(), version=version), metadata=metadata)

    assert updated.id == entry_id
    assert updated.fields.title == "Edited"
    assert list(updated.fields.tags) == ["calm"]
    assert updated.version != version
    assert journal.get_entry(user_id, entry_id)["category"] == "work"


def test_update_journal_entry_refuses_stale_version(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    entry_id = _entry(user_id, "Walk", "2026-12-01")
    stale = journal.entry_version(journal.get_entry(user_id, entry_id))
    journal.update_entry(user_id, entry_id, {"title": "Changed elsewhere"})

    with pytest.raises(grpc.RpcError) as error:
        stub.UpdateJournalEntry(chat_pb2.UpdateJournalEntryRequest(
            entry_id=entry_id, fields=_journal_fields(), version=stale), metadata=metadata)

    assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    assert "changed since you opened it" in error.value.details()
    assert journal.get_entry(user_id, entry_id)["title"] == "Changed elsewhere"


def test_update_journal_entry_retry_is_accepted(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    entry_id = _entry(user_id, "Walk", "2026-12-01")
    request = chat_pb2.UpdateJournalEntryRequest(
        entry_id=entry_id, fields=_journal_fields(),
        version=journal.entry_version(journal.get_entry(user_id, entry_id)))

    stub.UpdateJournalEntry(request, metadata=metadata)
    again = stub.UpdateJournalEntry(request, metadata=metadata)

    assert again.fields.title == "Edited"


def test_update_journal_entry_refuses_future_date(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    entry_id = _entry(user_id, "Walk", "2026-12-01")
    future = (date.today() + timedelta(days=30)).isoformat()

    code = _abort_code(stub.UpdateJournalEntry, chat_pb2.UpdateJournalEntryRequest(
        entry_id=entry_id, fields=_journal_fields(event_date=future),
        version=journal.entry_version(journal.get_entry(user_id, entry_id))), metadata)

    assert code == grpc.StatusCode.INVALID_ARGUMENT


def test_delete_journal_entry_and_missing_is_not_found(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    entry_id = _entry(user_id, "Walk", "2026-12-01")
    request = chat_pb2.DeleteJournalEntryRequest(
        entry_id=entry_id, version=journal.entry_version(journal.get_entry(user_id, entry_id)))

    assert stub.DeleteJournalEntry(request, metadata=metadata).success
    assert journal.get_entry(user_id, entry_id) is None
    assert _abort_code(stub.DeleteJournalEntry, request, metadata) == grpc.StatusCode.NOT_FOUND


# --------------------------------------------------------------------------- #
# Tracker edits and deletes
# --------------------------------------------------------------------------- #
def test_update_tracker_record_replaces_amounts(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    record_id = _record(user_id, chat, "2026-12-01", [("km", 5), ("min", 28)])
    version = trackers.version_of(trackers.get_record(user_id, record_id))

    updated = stub.UpdateTrackerRecord(chat_pb2.UpdateTrackerRecordRequest(
        record_id=record_id, version=version,
        fields=chat_pb2.TrackerFields(category="workout", event_date="2026-12-02", note="hill",
                                      amounts=[chat_pb2.TrackerAmount(unit="km", amount=6.5)])),
        metadata=metadata)

    assert updated.id == record_id
    assert [(a.unit, a.amount) for a in updated.fields.amounts] == [("km", 6.5)]
    assert updated.fields.note == "hill"
    stored = trackers.get_record(user_id, record_id)
    assert stored["amounts"] == [{"unit": "km", "amount_x100": 650}]
    assert stored["event_date"] == "2026-12-02"


def test_update_tracker_record_refuses_stale_version(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    record_id = _record(user_id, chat, "2026-12-01", [("km", 5)])

    code = _abort_code(stub.UpdateTrackerRecord, chat_pb2.UpdateTrackerRecordRequest(
        record_id=record_id, version="stale",
        fields=chat_pb2.TrackerFields(category="workout", event_date="2026-12-01",
                                      amounts=[chat_pb2.TrackerAmount(unit="km", amount=9)])),
        metadata)

    assert code == grpc.StatusCode.FAILED_PRECONDITION
    assert trackers.get_record(user_id, record_id)["amounts"][0]["amount_x100"] == 500


def test_delete_tracker_record(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    record_id = _record(user_id, chat, "2026-12-01", [("km", 5)])
    version = trackers.version_of(trackers.get_record(user_id, record_id))

    assert _abort_code(stub.DeleteTrackerRecord, chat_pb2.DeleteTrackerRecordRequest(
        record_id=record_id, version="stale"), metadata) == grpc.StatusCode.FAILED_PRECONDITION
    assert stub.DeleteTrackerRecord(chat_pb2.DeleteTrackerRecordRequest(
        record_id=record_id, version=version), metadata=metadata).success
    assert trackers.get_record(user_id, record_id) is None


def test_list_tracker_records_pages_with_total(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    for day in range(1, 6):
        _record(user_id, chat, f"2026-11-0{day}", [("km", day)])

    first = stub.ListTrackerRecords(chat_pb2.ListTrackerRecordsRequest(limit=2), metadata=metadata)
    last = stub.ListTrackerRecords(
        chat_pb2.ListTrackerRecordsRequest(limit=2, offset=4), metadata=metadata)

    assert [r.fields.event_date for r in first.records] == ["2026-11-05", "2026-11-04"]
    assert first.total_count == 5
    assert [r.fields.event_date for r in last.records] == ["2026-11-01"]
    assert _abort_code(stub.ListTrackerRecords, chat_pb2.ListTrackerRecordsRequest(limit=101),
                       metadata) == grpc.StatusCode.INVALID_ARGUMENT


def test_stale_journal_delete_is_failed_precondition(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    entry_id = _entry(user_id, "Walk", "2026-12-01")
    code = _abort_code(stub.DeleteJournalEntry, chat_pb2.DeleteJournalEntryRequest(
        entry_id=entry_id, version="stale"), metadata)
    assert code == grpc.StatusCode.FAILED_PRECONDITION
    assert journal.get_entry(user_id, entry_id) is not None


def test_an_undo_refuses_a_note_changed_since(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    note_id = db.save_note(user_id, "Milk", "buy oat milk")
    db.update_note(user_id, note_id, "Milk", "my own text")
    expected = chat_pb2.UndoExpected(title="Milk", content="buy oat milk")

    with pytest.raises(grpc.RpcError) as error:
        stub.UpdateNote(chat_pb2.UpdateNoteRequest(
            note_id=note_id, title="Milk", content="buy milk", expected=expected),
            metadata=metadata)

    assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    assert error.value.details() == db.CHANGED_SINCE
    assert [n["content"] for n in db.search_notes(user_id, "")] == ["my own text"]
    # The sidebar's edit sends no `expected`: the last write wins.
    stub.UpdateNote(chat_pb2.UpdateNoteRequest(
        note_id=note_id, title="Milk", content="mine"), metadata=metadata)


def test_an_undo_writes_back_a_memory_still_as_changed(grpc_runtime):
    from backend.chat import memory_store

    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    memory_id = memory_store.save_memory(user_id, "Style", "long answers")
    expected = chat_pb2.UndoExpected(title="Style", content="short answers")
    code = _abort_code(stub.UpdateMemory, chat_pb2.UpdateMemoryRequest(
        memory_id=memory_id, title="Style", content="x", expected=expected), metadata)
    assert code == grpc.StatusCode.FAILED_PRECONDITION

    expected = chat_pb2.UndoExpected(title="Style", content="long answers")
    saved = stub.UpdateMemory(chat_pb2.UpdateMemoryRequest(
        memory_id=memory_id, title="Style", content="short", expected=expected),
        metadata=metadata)
    assert saved.memory.content == "short"


def test_an_undo_refuses_a_task_done_since(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    task_id = db.create_task(user_id, "Call Sam")
    expected = chat_pb2.UndoExpected(title="Call Sam")
    undo = chat_pb2.UpdateTaskRequest(task_id=task_id, title="Call Bo", keep_deadline=True,
                                      idempotency_key="undo-1", expected=expected)
    db.complete_task(user_id, task_id)
    assert _abort_code(stub.UpdateTask, undo, metadata) == grpc.StatusCode.FAILED_PRECONDITION

    db.reopen_task_idempotent(user_id, task_id, "reopen-1")
    assert stub.UpdateTask(undo, metadata=metadata).task.title == "Call Bo"
