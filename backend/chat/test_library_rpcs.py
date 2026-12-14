"""The sidebar library RPCs chat still serves: notes, and Undo's checked writes.
(Journal entries and tracker records are served by records.)"""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import grpc
import pytest

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2
from backend.chat import db
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401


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


def test_list_rpcs_only_return_own_rows(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("someone_else", "correct-horse")
    db.save_note(other, "theirs", "secret")
    assert list(stub.ListNotes(chat_pb2.ListNotesRequest(), metadata=metadata).notes) == []


# --------------------------------------------------------------------------- #
# Journal edits and deletes
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Tracker edits and deletes
# --------------------------------------------------------------------------- #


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
