"""The LLM library reaches data only through ports.ChatData, which the host passes in."""

import inspect
from types import SimpleNamespace

from google.genai import types

from backend.chat.llm_data import ChatDataAdapter
from backend.llm import ports
from backend.llm.fake_async import collect_turn, router_handoff
from backend.llm.testing import FakeChatData
from backend.llm.turn_control import TurnControl


def _port_methods(port=ports.ChatData) -> dict[str, inspect.Signature]:
    return {
        name: inspect.signature(value)
        for name, value in vars(port).items()
        if not name.startswith("_") and callable(value)
    }


def _params(signature: inspect.Signature) -> list[str]:
    return [name for name in signature.parameters if name != "self"]


def test_every_port_method_is_served_by_records_or_by_chat():
    """Plan 2b: the web app's RemoteData calls records for notes, memories and
    tasks and chat's CallData for the rest; together they cover the port."""
    from backend.chat import data_rpc
    from backend.orchestrator.llm_ports import RemoteData

    methods = _port_methods()
    assert len(methods) > 20
    adapter = ChatDataAdapter()
    mismatched = {}
    for name, expected in methods.items():
        if name in data_rpc.METHODS:
            target = getattr(adapter, name, None)
        else:
            target = RemoteData.__dict__.get(name)
        if not callable(target) or _params(inspect.signature(target)) != _params(expected):
            mismatched[name] = _params(expected)
    assert mismatched == {}
    assert not set(data_rpc.METHODS) & set(RemoteData.__dict__)


def test_records_adapter_implements_every_records_port_method():
    from backend.orchestrator.llm_ports import RecordsAdapter

    adapter, methods = RecordsAdapter(), _port_methods(ports.RecordsPort)
    assert len(methods) > 10
    assert {name for name, expected in methods.items()
            if _params(inspect.signature(getattr(adapter, name))) != _params(expected)} == set()
    assert ports.records().__class__ is RecordsAdapter


def _response(*parts):
    return SimpleNamespace(
        candidates=[SimpleNamespace(
            content=types.Content(role="model", parts=list(parts)), finish_reason=None)],
        text="",
    )


class _Models:
    def __init__(self, calls):
        self.calls = list(calls)

    def count_tokens(self, *, model, contents):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        handoff = router_handoff(config, self.calls[0] if self.calls else [])
        if handoff is not None:
            return iter([handoff])
        return iter(self.calls.pop(0))


def test_a_turn_runs_on_fake_chat_data():
    data = FakeChatData()
    client = SimpleNamespace(models=_Models([
        [_response(types.Part(function_call=types.FunctionCall(
            name="save_note", args={"title": "Boiler", "content": "Service due"})))],
        [_response(types.Part(text="Saved your note."))],
    ]))

    events = collect_turn(
        "Save a note about the boiler", client, "test-model", [], 7, "request-1",
        control=TurnControl(), data=data,
    )

    assert data.notes == [{"user_id": 7, "title": "Boiler", "content": "Service due"}]
    assert [e[1] for e in events if e[0] == "tool_result"] == ["save_note"]
