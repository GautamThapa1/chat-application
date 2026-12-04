"""Adding a list of tasks with one create_tasks call."""

import json
import sqlite3

import pytest

from backend.service import db, gemini_chat
from backend.service.gemini.agent.supervisor import agent_prompt
from backend.service.gemini_chat import dispatch_tool_call
from tests.service.test_defect_fixes import part_call, part_text, response, run
from backend.service.turn_control import TurnControl


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "bulk.db"))
    monkeypatch.setenv("DATABASE_KEY", "bulk-test-key")
    db.init_db()
    return db.register_user("bulk_user", "correct-horse")


def call(user_id, tasks, anchor=4, request="r1", name="create_tasks", control=None):
    return dispatch_tool_call(
        name, {"tasks": tasks} if name == "create_tasks" else tasks, user_id,
        user_message="m", history=[], confirmation_token="t",
        idempotency_key=f"{request}:0:0",
        control=control or TurnControl(conversation_id=1, turn_anchor=anchor),
    ).response


def titles(user_id):
    return sorted(task["title"] for task in db.get_tasks(user_id))


def test_saves_every_task(user):
    result = call(user, [{"title": "A"}, {"title": "B", "due_at_local": "2099-01-01"},
                         {"title": "C"}])
    assert result["added_count"] == 3 and result["failed"] == []
    assert result["status"] == "📌 Tasks added"
    assert result["added"][1]["due_at_local_display"]
    assert titles(user) == ["A", "B", "C"]


def test_long_list(user):
    wanted = [f"Task {n:02}" for n in range(50)]
    result = call(user, [{"title": title} for title in wanted])
    assert result["added_count"] == 50
    assert [item["title"] for item in result["added"]] == wanted
    assert titles(user) == wanted


def test_over_the_cap_saves_nothing(user):
    result = call(user, [{"title": f"T{n}"} for n in range(51)])
    assert result["not_added_count"] == 51
    assert "Nothing was saved" in result["error"]
    assert titles(user) == []


def test_bad_items_do_not_stop_good_ones(user):
    result = call(user, [
        {"title": "good"}, {"title": "  "}, {"title": "x", "due_at_local": "someday"},
        "text", None, {"title": 5}, {"title": "y", "color": "red"}, {"title": "also"},
    ])
    assert result["added_count"] == 2 and result["failed_count"] == 6
    assert [item["position"] for item in result["failed"]] == [2, 3, 4, 5, 6, 7]
    assert all(item["reason"] for item in result["failed"])
    assert result["status"] == "⚠️ Some tasks were not added"
    assert titles(user) == ["also", "good"]


def test_all_bad(user):
    result = call(user, [{"title": " "}, {"title": ""}])
    assert result["added_count"] == 0
    assert result["status"] == "⚠️ No tasks were added"
    assert titles(user) == []


@pytest.mark.parametrize("tasks", [[], "a", None])
def test_empty_or_non_list_is_an_error(user, tasks):
    assert "error" in call(user, tasks)
    assert titles(user) == []


def test_repeats_are_saved_once(user):
    result = call(user, [{"title": "A"}, {"title": " A "},
                         {"title": "A", "due_at_local": "2099-01-01"}])
    assert result["added_count"] == 2
    assert result["repeated"] == [{"position": 2, "title": "A"}]
    assert titles(user) == ["A", "A"]


def test_past_deadline_warns(user):
    result = call(user, [{"title": "A", "due_at_local": "2000-01-01"}])
    assert "warning" in result["added"][0]


def test_resend_creates_nothing_new(user):
    items = [{"title": "A"}, {"title": "B"}]
    call(user, items)
    again = call(user, items, request="r2")
    assert again["added_count"] == 2
    assert titles(user) == ["A", "B"]


def test_resend_after_single_create_task(user):
    call(user, {"title": "A"}, name="create_task")
    call(user, [{"title": "A"}, {"title": "B"}], request="r2")
    assert titles(user) == ["A", "B"]


def test_deleted_task_is_created_again(user):
    call(user, [{"title": "A"}])
    assert db.delete_task(user, db.get_tasks(user)[0]["id"])
    call(user, [{"title": "A"}], request="r2")
    assert titles(user) == ["A"]


def test_without_a_turn_anchor(user):
    control = TurnControl()
    call(user, [{"title": "A"}, {"title": "B"}], control=control)
    call(user, [{"title": "A"}, {"title": "B"}], control=control)
    assert titles(user) == ["A", "B"]


def test_database_failure_part_way(user, monkeypatch):
    real = db.create_task_idempotent

    def flaky(user_id, title, due, key):
        if title == "B":
            raise sqlite3.OperationalError("secret detail")
        return real(user_id, title, due, key)

    monkeypatch.setattr(db, "create_task_idempotent", flaky)
    result = call(user, [{"title": "A"}, {"title": "B"}, {"title": "C"}])
    assert result["added_count"] == 2
    assert result["failed"][0]["reason"] == "Could not be saved."
    assert "secret detail" not in json.dumps(result)
    assert titles(user) == ["A", "C"]


def test_blocked_while_regenerating(user):
    result = call(user, [{"title": "A"}], control=TurnControl(allow_writes=False))
    assert "error" in result
    assert titles(user) == []


def test_users_are_separate(user):
    other = db.register_user("other_user", "correct-horse")
    call(user, [{"title": "A"}])
    assert titles(other) == []


def test_prompt_directs_lists_to_create_tasks():
    assert "create_tasks" in agent_prompt("tasks")
    assert "create_tasks" in gemini_chat.SYSTEM_INSTRUCTION


def test_long_list_through_the_agent(user, monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "single")
    wanted = [{"title": f"Task {n:02}"} for n in range(30)]
    events, saved, _ = run(
        [response(part_call("create_tasks", tasks=wanted))],
        [response(part_text("Added 30 tasks."))],
        user_id=user,
    )
    results = [event for event in events if event[0] == "tool_result"]
    assert len(results) == 1 and results[0][2]["added_count"] == 30
    assert saved == "Added 30 tasks."
    assert len(titles(user)) == 30


def test_prompt_keeps_the_reply_short_because_the_card_lists_the_tasks():
    prompt = " ".join(agent_prompt("tasks").split())
    assert "do not list the added tasks" in prompt
    assert "how many were added" in prompt
    assert "each task that was not added with its reason" in prompt
