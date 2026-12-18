"""Showing the task list: one sentence written by code and a marker the browser
draws as a card. The only model call is the router's."""

import pytest

from backend.chat import db
from backend.chat.grpc_test_support import make_user
from backend.llm import ports
from backend.llm.graph import task_list
from backend.llm.runner import without_task_cards
from tests.chat.test_supervisor import Models, call, response, turn


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "tl.db"))
    monkeypatch.setenv("DATABASE_KEY", "task-list-key")
    db.init_db()
    return make_user("tl_user", "correct-horse")


def task(user_id, title, done=False):
    data = ports.data()
    made = data.create_task_idempotent(user_id, title, "", f"make-{title}")
    if done:
        data.complete_task_idempotent(user_id, made["id"], f"done-{title}")


def ask(user_id, message, **args):
    models = Models(streams=[[response(call(
        "transfer_to_task_list", instruction=message, **args))]])
    reply, _ = turn(user_id, models, message)
    return reply, models


def test_pending_tasks_are_counted_by_code_with_one_model_call(user):
    task(user, "rent")
    task(user, "gym", done=True)
    reply, models = ask(user, "show my tasks")
    assert reply == "You have 1 pending task.\n\n[[tasks:pending]]"
    assert len(models.stream_configs) == 1


@pytest.mark.parametrize("show, sentence", [
    ("completed", "You have completed 1 task."),
    ("all", "You have 3 tasks: 2 pending and 1 completed."),
    ("nonsense", "You have 2 pending tasks."),
])
def test_the_router_chooses_which_tasks(user, show, sentence):
    for title in ("a", "b"):
        task(user, title)
    task(user, "c", done=True)
    reply, _ = ask(user, "tasks", show=show)
    assert reply.startswith(sentence + "\n\n[[tasks:")


def test_overdue_tasks_are_named_and_an_empty_list_has_no_card(user):
    assert ask(user, "show my tasks")[0] == "You have no tasks yet."
    late = {"completed": False, "due_at_utc": "2000-01-01T00:00:00+00:00", "legacy_due_date": ""}
    soon = {**late, "due_at_utc": "2999-01-01T00:00:00+00:00"}
    assert task_list.sentence([late, soon], "pending", "2026-12-18") == (
        "You have 2 pending tasks, 1 of them overdue.")
    dated = {**late, "due_at_utc": "", "legacy_due_date": "2026-12-17"}
    assert "1 of them overdue" in task_list.sentence([dated], "pending", "2026-12-18")


def test_the_marker_is_not_shown_to_the_model_again():
    history = [{"role": "user", "content": "[[tasks:all]]"},
               {"role": "assistant", "content": "You have 1 pending task.\n\n[[tasks:pending]]"}]
    assert without_task_cards(history) == [
        history[0], {"role": "assistant", "content": "You have 1 pending task."}]
