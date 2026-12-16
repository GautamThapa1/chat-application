"""Task 6b: a turn routed to tasks reads the latest tasks before the
specialist's first call, never the history."""

from tests import records_data
import logging

from backend.chat import db
from backend.chat.checkpoint_store import agent_saver, thread_id_for
from backend.llm import gemini_chat, ports
from backend.llm.graph import task_snapshot
from tests.chat.test_supervisor import Models, call, response, text, turn, user  # noqa: F401


def snapshot_parts(contents):
    """The list_tasks response parts in a request's contents."""
    return [p.function_response for c in contents for p in c.parts or []
            if p.function_response and p.function_response.name == "list_tasks"]


class Recording(Models):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contents = []

    def generate_content_stream(self, *, model, contents, config):
        self.contents.append(list(contents))
        yield from super().generate_content_stream(model=model, contents=contents, config=config)


def ask_tasks(user_id, message="when is my meeting", history=None, **control):
    models = Recording(streams=[[response(call("transfer_to_tasks", instruction=message))],
                                [response(text("At 3 PM."))]])
    reply, _ = turn(user_id, models, message, **control)
    return reply, models


def test_tasks_turn_fetches_the_snapshot_before_the_first_call(user):
    records_data.remote(user).create_task_idempotent(user, "Meeting", "2026-12-20T11:00", "k1")
    _, models = ask_tasks(user)
    router, first = models.contents
    assert snapshot_parts(router) == []
    [found] = snapshot_parts(first)
    assert [t["title"] for t in found.response["current_tasks"]] == ["Meeting"]
    assert found.response["fetched_at"]
    # Right after the user's message: Gemini takes a model function call only
    # after a user turn or a function response (a 400 otherwise, seen live).
    assert first[-3].role == "user" and first[-3].parts[0].text == "when is my meeting"
    assert first[-2].role == "model" and first[-2].parts[0].function_call.name == "list_tasks"


def test_snapshot_reflects_a_change_made_after_the_earlier_reply(user):
    task = records_data.remote(user).create_task_idempotent(user, "Meeting", "2026-12-12T11:00", "k1")
    records_data.remote(user).update_task_deadline_idempotent(user, task["id"], "2026-12-12T15:00", "k2")
    _, models = ask_tasks(user)
    [found] = snapshot_parts(models.contents[1])
    [current] = found.response["current_tasks"]
    assert "15:00" in current["due_at_utc"] or "3:00" in current.get("due_at_local_display", "")


def test_snapshot_ids_allow_change_by_id_without_listing(user):
    task = records_data.remote(user).create_task_idempotent(user, "Meeting", "2026-12-20T11:00", "k1")
    from backend.llm.turn_control import TurnControl

    control = TurnControl()
    task_snapshot.fetch(user, control)
    assert gemini_chat._unseen_id("delete_task", {"task_id": task["id"]}, control) is None


def test_records_down_gives_the_error_not_history(user, monkeypatch):
    def down(*_):
        raise ports.RecordsUnavailable

    records_data.patch_port(monkeypatch, "get_tasks", down)
    _, models = ask_tasks(user)
    [found] = snapshot_parts(models.contents[1])
    assert found.response == {"error": "Could not load your tasks right now."}


def test_snapshot_never_enters_history_or_checkpoint(user):
    records_data.remote(user).create_task_idempotent(user, "Secret meeting", "2026-12-20T11:00", "k1")
    chat = db.create_conversation(user, "A")["id"]
    ask_tasks(user, conversation_id=chat)
    saved = agent_saver().get_tuple(
        {"configurable": {"thread_id": thread_id_for(user, chat), "checkpoint_ns": ""}})
    assert saved is None or "Secret meeting" not in repr(saved.checkpoint)


def test_snapshot_is_logged_as_a_tool_call_without_content(user, caplog):
    caplog.set_level(logging.INFO, logger="backend")
    records_data.remote(user).create_task_idempotent(user, "Secret meeting", "2026-12-20T11:00", "k1")
    ask_tasks(user)
    lines = [r.getMessage() for r in caplog.records]
    assert any(line.startswith("Tool list_tasks ok ms=") for line in lines)
    assert not any("Secret meeting" in line for line in lines)


def test_a_model_call_always_follows_a_user_turn_or_a_function_response(user):
    """Gemini's rule, checked on every request the tasks agent sends."""
    records_data.remote(user).create_task_idempotent(user, "Meeting", "2026-12-20T11:00", "k1")
    _, models = ask_tasks(user)
    for contents in models.contents:
        for before, content in zip(contents, contents[1:]):
            if any(p.function_call for p in content.parts or []):
                assert before.role == "user", [c.role for c in contents]
        assert not any(p.function_call for p in contents[0].parts or [])
