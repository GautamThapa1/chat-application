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


def test_call_data_does_not_serve_the_records_port(grpc_runtime):
    # The web app reaches records itself (plan 2b): chat calls no records method.
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    with pytest.raises(grpc.RpcError) as error:
        _call(stub, metadata, "tracker_totals", start="2026-12-01", end=None)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_call_data_does_not_serve_applying_a_proposal(grpc_runtime):
    # Cards are applied by a Save in the web app, never through chat.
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
