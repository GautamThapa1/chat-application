"""Graph state saved per conversation.

SQLite messages stay the source of truth: every turn rebuilds the model's
input from them. The checkpoint is a per-conversation record of the last turn.
"""

from tests import records_data
from types import SimpleNamespace

from backend.llm.graph.task_snapshot import is_snapshot  # the tasks snapshot is not a tool round
import pytest
from google.genai import types
from langchain_core.messages import AIMessage, ToolMessage

from backend.chat.grpc_test_support import make_user
from backend.chat import db
from backend.chat.checkpoint_store import SqlCipherSaver, agent_saver, thread_id_for
from backend.llm.fake_async import collect_turn
from backend.llm.graph.graph import get_agent_graph
from backend.llm.fake_async import router_handoff
from backend.llm.turn_control import TurnControl


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "ckpt.db"))
    monkeypatch.setenv("DATABASE_KEY", "checkpoint-test-key")
    db.init_db()
    return make_user("ck_user", "correct-horse")


def text(value):
    return types.Part(text=value)


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def response(*parts):
    return SimpleNamespace(
        candidates=[SimpleNamespace(
            content=types.Content(role="model", parts=list(parts)), finish_reason=None)],
        text="".join(part.text or "" for part in parts),
    )


def _after_tools(contents):
    """True for a model call that follows tool results."""
    return any(p.function_response and not is_snapshot(p) for p in contents[-1].parts or [])


class Models:
    """Fake Gemini: `streams` answer streamed calls, `replies` the others, in order."""

    def __init__(self, streams=(), replies=()):
        self.streams, self.replies = list(streams), list(replies)
        self.contents = []

    def count_tokens(self, **_):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        if not _after_tools(contents):
            handoff = router_handoff(config, self.streams[0])
            if handoff is not None:
                yield handoff
                return
        self.contents.append(list(contents))
        yield from [self.replies.pop(0)] if _after_tools(contents) else self.streams.pop(0)

    def generate_content(self, *, model, contents, config):
        raise AssertionError("Unexpected non-streaming Gemini call")


def turn(user_id, conversation_id, message, models, history=(), request_id="req"):
    events = collect_turn(
        message, SimpleNamespace(models=models), "m", list(history), user_id, request_id,
        control=TurnControl(conversation_id=conversation_id),
    )
    return "".join(e[1] for e in events if e[0] in ("chunk", "final")), events


def saved_state(user_id, conversation_id):
    graph = get_agent_graph(agent_saver())
    return graph.get_state({"configurable": {"thread_id": thread_id_for(user_id, conversation_id)}})


def test_graph_state_is_saved_per_conversation(user):
    chat_a = db.create_conversation(user, "A")["id"]
    chat_b = db.create_conversation(user, "B")["id"]
    models = Models(
        streams=[[response(call("list_tasks"))], [response(text("hello B"))]],
        replies=[response(text("No tasks."))],
    )

    reply_a, _ = turn(user, chat_a, "my tasks?", models)
    reply_b, _ = turn(user, chat_b, "hi", models, request_id="req2")

    assert reply_a == "No tasks."
    assert reply_b == "hello B"
    state_a = saved_state(user, chat_a).values
    state_b = saved_state(user, chat_b).values
    assert any(isinstance(m, ToolMessage) and m.name == "list_tasks" for m in state_a["messages"])
    assert not any(isinstance(m, ToolMessage) for m in state_b["messages"])
    assert state_a["request_id"] == "req"


def test_next_turn_starts_fresh_and_still_streams(user):
    chat = db.create_conversation(user, "A")["id"]
    models = Models(
        streams=[[response(call("list_tasks"))], [response(text("second"))]],
        replies=[response(text("first"))],
    )
    turn(user, chat, "one", models)

    reply, events = turn(
        user, chat, "two", models,
        history=[{"role": "user", "content": "one"}, {"role": "assistant", "content": "first"}],
        request_id="req2",
    )

    assert reply == "second"
    assert [e[0] for e in events] == ["chunk"]  # streamed, not a one-piece final
    state = saved_state(user, chat).values
    assert [m.content for m in state["messages"]] == ["second"]
    assert state["round_index"] == 0
    # The model input was rebuilt from SQLite history, not from the old state.
    assert [c.parts[0].text for c in models.contents[-1]] == ["one", "first", "two"]


def test_only_the_latest_checkpoint_is_kept(user):
    chat = db.create_conversation(user, "A")["id"]
    models = Models(streams=[[response(call("list_tasks"))]], replies=[response(text("done"))])
    turn(user, chat, "tasks", models)

    history = list(get_agent_graph(agent_saver()).get_state_history(
        {"configurable": {"thread_id": thread_id_for(user, chat)}}))
    assert len(history) == 1


def test_checkpoints_hold_no_runtime_objects(user):
    chat = db.create_conversation(user, "A")["id"]
    turn(user, chat, "hi", Models(streams=[[response(text("hey"))]]))

    snapshot = saved_state(user, chat)
    assert "app_context" not in snapshot.metadata
    assert "thread_id" in snapshot.config["configurable"]


def test_state_survives_a_new_saver_instance(user):
    chat = db.create_conversation(user, "A")["id"]
    turn(user, chat, "hi", Models(streams=[[response(text("hey"))]]))

    fresh = SqlCipherSaver().get_tuple(
        {"configurable": {"thread_id": thread_id_for(user, chat), "checkpoint_ns": ""}})
    messages = fresh.checkpoint["channel_values"]["messages"]
    assert isinstance(messages[-1], AIMessage) and messages[-1].content == "hey"
    contents = fresh.checkpoint["channel_values"]["contents"]
    assert isinstance(contents[0], types.Content) and contents[0].parts[0].text == "hi"


def test_deleting_a_conversation_deletes_its_state(user):
    chat = db.create_conversation(user, "A")["id"]
    turn(user, chat, "hi", Models(streams=[[response(text("hey"))]]))

    assert db.delete_conversation(user, chat)
    assert not saved_state(user, chat).values


def test_deleting_a_task_clears_saved_tool_results(user):
    chat = db.create_conversation(user, "A")["id"]
    task = records_data.create_task(user, "secret errand")
    models = Models(streams=[[response(call("list_tasks"))]], replies=[response(text("ok"))])
    turn(user, chat, "tasks", models)

    # The web app's delete route deletes in records, then asks chat to forget
    # the saved states that may quote the task (ForgetUnparked).
    from backend.chat import checkpoint_store

    records_data.delete_task(user, task)
    conn = db.get_connection()
    try:
        with conn:
            checkpoint_store.forget_unparked(conn, user)
    finally:
        conn.close()
    assert not saved_state(user, chat).values


def test_other_users_cannot_share_a_thread(user):
    other = make_user("someone", "correct-horse")
    assert thread_id_for(user, 5) != thread_id_for(other, 5)


def test_turn_without_a_conversation_leaves_no_state(user):
    turn(user, None, "hi", Models(streams=[[response(text("hey"))]]))
    assert list(SqlCipherSaver().list(None)) == []


def test_show_conversation_state_script_prints_the_tool_calls(user, capsys):
    import runpy

    chat = db.create_conversation(user, "A")["id"]
    models = Models(streams=[[response(call("list_tasks"))]], replies=[response(text("none"))])
    turn(user, chat, "tasks", models)

    script = runpy.run_path("scripts/show_conversation_state.py")
    script["main"](user, chat)
    printed = capsys.readouterr().out
    assert "list_tasks" in printed and "request req" in printed
    script["main"](user, 999)
    assert "No saved state" in capsys.readouterr().out


def test_saver_loads_only_allowlisted_types_and_still_round_trips(user, caplog):
    # LangGraph will block unregistered types in a future version, so the
    # saver must allow exactly what it stores instead of "anything, with a warning".
    assert SqlCipherSaver().serde._allowed_msgpack_modules is not True

    chat = db.create_conversation(user, "A")["id"]
    models = Models(streams=[[response(call("list_tasks"))]], replies=[response(text("none"))])
    turn(user, chat, "tasks", models)

    values = SqlCipherSaver().get_tuple(
        {"configurable": {"thread_id": thread_id_for(user, chat), "checkpoint_ns": ""}}
    ).checkpoint["channel_values"]
    assert all(isinstance(c, types.Content) for c in values["contents"])
    assert all(isinstance(c, types.Content) for c in values["agent_contents"])
    assert "unregistered type" not in caplog.text


@pytest.mark.asyncio
async def test_checkpointer_async_methods_round_trip(user):
    from langgraph.checkpoint.base import empty_checkpoint

    chat = db.create_conversation(user, "Async")["id"]
    saver = SqlCipherSaver()
    thread = thread_id_for(user, chat)
    checkpoint = empty_checkpoint()
    config = {"configurable": {"thread_id": thread, "checkpoint_ns": ""}}

    saved = await saver.aput(config, checkpoint, {"source": "input", "step": 0}, {})
    await saver.aput_writes(saved, [("messages", "hi")], "task-1")
    found = await saver.aget_tuple(saved)
    listed = [item async for item in saver.alist(config)]

    assert found.checkpoint["id"] == checkpoint["id"]
    assert found.pending_writes == [("task-1", "messages", "hi")]
    assert [item.checkpoint["id"] for item in listed] == [checkpoint["id"]]

    await saver.adelete_thread(thread)
    assert await saver.aget_tuple(config) is None


# --- image bytes never reach checkpoint rows -------------------------------

SECRET = b"\x89PNG\r\n\x1a\nDISTINCTIVE-IMAGE-BYTES-0123456789"


def _image_content():
    return types.Content(role="user", parts=[
        types.Part.from_text(text="what is this"),
        types.Part.from_bytes(data=SECRET, mime_type="image/png"),
    ])


def _all_stored_bytes():
    conn = db.get_connection()
    try:
        blobs = []
        for table in ("agent_checkpoints", "agent_checkpoint_writes"):
            for row in conn.execute(f"SELECT * FROM {table}").fetchall():
                blobs.extend(bytes(v) if isinstance(v, (bytes, memoryview)) else str(v).encode()
                             for v in tuple(row))
        return b"\n".join(blobs)
    finally:
        conn.close()


def test_put_strips_image_bytes_but_keeps_text_and_the_original(user):
    chat = db.create_conversation(user, "A")["id"]
    content = _image_content()
    checkpoint = {"v": 4, "id": "0001", "ts": "t", "channel_values": {"contents": [content]},
                  "channel_versions": {}, "versions_seen": {}}
    config = {"configurable": {"thread_id": thread_id_for(user, chat), "checkpoint_ns": ""}}

    SqlCipherSaver().put(config, checkpoint, {"source": "loop", "step": 0}, {})

    stored = _all_stored_bytes()
    assert SECRET not in stored and b"DISTINCTIVE-IMAGE" not in stored
    loaded = SqlCipherSaver().get_tuple(config).checkpoint["channel_values"]["contents"][0]
    assert [p.text for p in loaded.parts] == ["what is this", "[image omitted from checkpoint]"]
    assert content.parts[1].inline_data.data == SECRET  # the live object is untouched


def test_put_writes_strips_image_bytes_but_keeps_the_original(user):
    chat = db.create_conversation(user, "A")["id"]
    content = _image_content()
    config = {"configurable": {"thread_id": thread_id_for(user, chat),
                               "checkpoint_ns": "", "checkpoint_id": "0001"}}

    SqlCipherSaver().put_writes(config, [("contents", [content])], "task-1")

    assert SECRET not in _all_stored_bytes()
    assert content.parts[1].inline_data.data == SECRET
    assert content.parts[0].text == "what is this"


def test_a_turn_with_an_image_checkpoints_no_image_bytes(user):
    chat = db.create_conversation(user, "A")["id"]
    models = Models(streams=[[response(call("list_tasks"))]], replies=[response(text("Done."))])
    image = {"mime": "image/png", "data": SECRET}

    events = collect_turn(
        "is this on my tasks?", SimpleNamespace(models=models), "m", [], user, "req-img",
        control=TurnControl(conversation_id=chat), images=[image],
    )

    assert "Done." in "".join(e[1] for e in events if e[0] in ("chunk", "final"))
    assert len(models.contents) == 2  # tool round: the model saw the image both times
    for sent in models.contents:
        # The user message (a tasks snapshot may come before it, Task 6b).
        assert any(p.inline_data and p.inline_data.data == SECRET
                   for content in sent for p in content.parts or [])
    assert saved_state(user, chat) is not None
    assert SECRET not in _all_stored_bytes()


PDF_SECRET = b"%PDF-1.4 DISTINCTIVE-PDF-BYTES-0123456789"


def test_put_strips_pdf_bytes_but_keeps_text(user):
    chat = db.create_conversation(user, "A")["id"]
    content = types.Content(role="user", parts=[
        types.Part.from_text(text="summarise"),
        types.Part.from_bytes(data=PDF_SECRET, mime_type="application/pdf"),
    ])
    checkpoint = {"v": 4, "id": "0001", "ts": "t", "channel_values": {"contents": [content]},
                  "channel_versions": {}, "versions_seen": {}}
    config = {"configurable": {"thread_id": thread_id_for(user, chat), "checkpoint_ns": ""}}

    SqlCipherSaver().put(config, checkpoint, {"source": "loop", "step": 0}, {})

    assert b"DISTINCTIVE-PDF" not in _all_stored_bytes()
    loaded = SqlCipherSaver().get_tuple(config).checkpoint["channel_values"]["contents"][0]
    assert loaded.parts[0].text == "summarise"
    assert content.parts[1].inline_data.data == PDF_SECRET  # the live object is untouched


def test_a_turn_with_a_pdf_checkpoints_no_pdf_bytes(user):
    chat = db.create_conversation(user, "A")["id"]
    models = Models(streams=[[response(call("list_tasks"))]], replies=[response(text("Done."))])

    collect_turn(
        "is this on my tasks?", SimpleNamespace(models=models), "m", [], user, "req-pdf",
        control=TurnControl(conversation_id=chat),
        images=[{"mime": "application/pdf", "data": PDF_SECRET}],
    )

    assert len(models.contents) == 2  # the model saw the PDF on both rounds
    for sent in models.contents:
        # The user message (a tasks snapshot may come before it, Task 6b).
        assert any(p.inline_data and p.inline_data.data == PDF_SECRET
                   and p.inline_data.mime_type == "application/pdf"
                   for content in sent for p in content.parts or [])
    assert saved_state(user, chat) is not None
    assert b"DISTINCTIVE-PDF" not in _all_stored_bytes()
