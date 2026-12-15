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


def test_call_data_saves_a_note_for_the_identity_user(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    kind, _, result = _call(stub, metadata, "save_note_idempotent",
                            title="Boiler", content="service", idempotency_key="k1")
    assert kind == "" and result["title"] == "Boiler"
    _, _, found = _call(stub, metadata, "search_notes", keyword="Boiler")
    assert [n["title"] for n in found] == ["Boiler"]


def test_call_data_never_takes_the_user_from_arguments(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("victim_user", "correct-horse")
    with pytest.raises(grpc.RpcError) as error:
        _call(stub, metadata, "get_tasks", user_id=other)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_call_data_refuses_unknown_methods(grpc_runtime):
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    for method in ("delete_conversation", "_write", "__class__"):
        with pytest.raises(grpc.RpcError) as error:
            _call(stub, metadata, method)
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_call_data_reports_input_errors_for_the_model(grpc_runtime):
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    kind, message, _ = _call(stub, metadata, "create_task_idempotent",
                             title="x", due_at_local="not a time", idempotency_key="k2")
    assert kind == "invalid_input" and message


def test_turn_create_adds_then_returns_the_same_item(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    args = dict(kind="note", title="Plan", content="text", key="turn:abc:1", claimed=[])
    _, _, first = _call(stub, metadata, "turn_create", **args)
    assert first["outcome"] == "created" and first["item"]["title"] == "Plan"
    _, _, again = _call(stub, metadata, "turn_create", **args)
    assert again["item"]["id"] == first["item"]["id"]
    assert len(db.search_notes(user_id, "Plan")) == 1
