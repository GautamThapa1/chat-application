"""The orchestrator's LLM ports over chat's CallData and checkpoint RPCs."""

from datetime import date

import pytest
from langgraph.checkpoint.base import empty_checkpoint

from backend.chat import db
from backend.chat.checkpoint_store import thread_id_for
from backend.chat.grpc_test_support import make_user
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.llm import ports
from backend.orchestrator.grpc_session import Identity
from backend.orchestrator.llm_ports import RemoteData, RemoteRecords, RpcCheckpointSaver


@pytest.fixture
def remote(grpc_runtime):
    user_id, _, conversation, _, start_server = grpc_runtime
    stub = start_server(_Client())
    who = Identity(user_id=user_id, timezone="UTC")
    return user_id, conversation, stub, who


@pytest.fixture
def data(records_runtime):
    who = Identity(user_id=7, timezone="UTC")
    return 7, RemoteData(None, who, records=records_runtime)


def test_remote_data_saves_and_finds_a_note_in_records(data):
    user_id, data = data
    saved = data.save_note_idempotent(user_id, "Boiler", "service", "k1")
    assert saved["title"] == "Boiler"
    assert [n["title"] for n in data.search_notes(user_id, "Boiler")] == ["Boiler"]
    items, total = data.list_memories(user_id)
    assert (items, total) == ([], 0)


def test_remote_data_uses_the_identity_not_the_argument(data):
    user_id, data = data
    with pytest.raises(PermissionError):
        data.get_tasks(user_id + 1)


def test_remote_data_raises_the_librarys_input_error(data):
    user_id, data = data
    with pytest.raises(ports.InvalidInput):
        data.create_task_idempotent(user_id, "x", "not a time", "k2")
    data.save_note_idempotent(user_id, "A", "b", "same")
    with pytest.raises(ports.IdempotencyConflict):
        data.save_note_idempotent(user_id, "Other", "b", "same")


def test_remote_data_titles_and_tasks(data):
    user_id, data = data
    assert data.note_title(user_id, 999) is None
    task = data.create_task_idempotent(user_id, "Call", "", "t1")
    assert data.open_task_title(user_id, task["id"]) == "Call"
    assert data.complete_task_idempotent(user_id, task["id"], "t2") == {"success": True}
    assert data.open_task_title(user_id, task["id"]) is None
    assert data.task_title(user_id, task["id"]) == "Call"
    assert [t["title"] for t in data.get_tasks(user_id)] == ["Call"]


def test_remote_turn_create_goes_through_the_request_tuple(data):
    user_id, data = data
    claimed: set = set()
    request = data.note_save_request(user_id, "Plan", "text")
    outcome, item, used = data.run_turn_create(user_id, "turn:abc:1", *request, claimed)
    assert outcome == "created" and item["title"] == "Plan" and used
    again = data.run_turn_create(user_id, "turn:abc:1", *request, claimed)
    assert again[1]["id"] == item["id"]  # the same slot returns the same item
    assert all(isinstance(pair, tuple) for pair in claimed)  # the server's claims, kept
    assert len(data.search_notes(user_id, "Plan")) == 1


def test_remote_records_sends_dates_as_iso(remote, monkeypatch):
    from backend.chat import data_rpc

    seen = {}
    monkeypatch.setattr(data_rpc._records, "tracker_totals",
                        lambda user_id, start, end, category="", unit="":
                        seen.update(start=start) or {"rows": []})
    user_id, _, stub, who = remote
    assert RemoteRecords(stub, who).tracker_totals(user_id, date(2026, 12, 1), None) == \
        {"rows": []}
    assert seen == {"start": date(2026, 12, 1)}


def test_rpc_checkpoint_saver_round_trips_through_chat(remote):
    user_id, conversation, stub, who = remote
    saver = RpcCheckpointSaver(stub, who)
    thread = thread_id_for(user_id, conversation)
    config = {"configurable": {"thread_id": thread, "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    stored = saver.put(config, checkpoint, {"step": 1}, {})
    saver.put_writes(stored, [("channel", "value")], "task-1")
    found = saver.get_tuple(config)
    assert found.checkpoint["id"] == checkpoint["id"]
    assert found.pending_writes == [("task-1", "channel", "value")]
    saver.delete_thread(thread)
    assert saver.get_tuple(config) is None


def test_remote_records_without_an_identity_uses_the_turns(remote):
    from backend.orchestrator.llm_ports import turn_identity

    user_id, _, stub, who = remote
    shared = RemoteRecords(stub)
    with pytest.raises(RuntimeError):
        shared.books_enabled(user_id)
    with turn_identity(who):
        with pytest.raises(PermissionError):
            shared.books_enabled(user_id + 1)
