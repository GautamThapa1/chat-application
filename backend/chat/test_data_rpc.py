"""CallData: the LLM library's data port served to a turn run outside chat."""

import json

import grpc
import pytest

from backend.chat import db
from backend.chat.grpc_test_support import make_user
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.generated import chat_pb2


def _call(stub, metadata, method, **args):
    response = stub.CallData(
        chat_pb2.DataCallRequest(method=method, args_json=json.dumps(args)), metadata=metadata)
    return response.error_kind, response.error_message, json.loads(response.result_json or "null")


def test_call_data_serves_chat_data_for_the_identity_user(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    kind, _, timezone = _call(stub, metadata, "user_timezone")
    assert kind == "" and timezone == db.get_user_timezone(user_id)


def test_call_data_never_takes_the_user_from_arguments(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("victim_user", "correct-horse")
    with pytest.raises(grpc.RpcError) as error:
        _call(stub, metadata, "user_timezone", user_id=other)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_call_data_refuses_unknown_methods(grpc_runtime):
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    # Notes, memories and tasks live in records (plan 2b): chat serves none of them.
    for method in ("delete_conversation", "_write", "__class__", "save_note_idempotent",
                   "get_tasks", "turn_create"):
        with pytest.raises(grpc.RpcError) as error:
            _call(stub, metadata, method)
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_call_data_serves_the_records_port_with_iso_dates(grpc_runtime, monkeypatch):
    from backend.chat import data_rpc

    seen = {}

    def fake_totals(user_id, start, end, category="", unit=""):
        seen.update(user_id=user_id, start=start, end=end, category=category)
        return {"rows": []}

    monkeypatch.setattr(data_rpc._records, "tracker_totals", fake_totals)
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    kind, _, result = _call(stub, metadata, "tracker_totals",
                            start="2026-12-01", end=None, category="food")
    from datetime import date
    assert kind == "" and result == {"rows": []}
    assert seen == {"user_id": user_id, "start": date(2026, 12, 1), "end": None,
                    "category": "food"}


def test_records_port_methods_without_a_user_take_none():
    from backend.chat import data_rpc

    assert data_rpc.call(7, "tracker_version", {"record": {"version": "v3"}}) == \
        data_rpc._records.tracker_version({"version": "v3"})


def test_call_data_does_not_serve_applying_a_proposal(grpc_runtime):
    # Cards are applied by a Save inside chat (the proposal must be pending there).
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    with pytest.raises(grpc.RpcError) as error:
        _call(stub, metadata, "apply_record_proposal", conversation_id=1, proposal={},
              edits=None)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_turn_create_refuses_a_malformed_claim_list(grpc_runtime):
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    with pytest.raises(grpc.RpcError) as error:
        _call(stub, metadata, "turn_create", kind="note", title="t", content="c",
              key="turn:x:1", claimed=[1, 2])
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
