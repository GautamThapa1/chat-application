"""Adding a list of tasks with one create_tasks call."""

from tests import records_data
import json
import sqlite3

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db
from backend.llm import gemini_chat
from backend.llm.graph.supervisor import agent_prompt
from backend.llm.gemini_chat import dispatch_tool_call
from backend.llm.turn_control import TurnControl


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "bulk.db"))
    monkeypatch.setenv("DATABASE_KEY", "bulk-test-key")
    db.init_db()
    return make_user("bulk_user", "correct-horse")


def call(user_id, tasks, anchor=4, request="r1", name="create_tasks", control=None):
    return dispatch_tool_call(
        name, {"tasks": tasks} if name == "create_tasks" else tasks, user_id,
        user_message="m", history=[], confirmation_token="t",
        idempotency_key=f"{request}:0:0",
        control=control or TurnControl(conversation_id=1, turn_anchor=anchor),
    ).response


def titles(user_id):
    return sorted(task["title"] for task in records_data.get_tasks(user_id))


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
    assert records_data.delete_task(user, records_data.get_tasks(user)[0]["id"])
    call(user, [{"title": "A"}], request="r2")
    assert titles(user) == ["A"]


def test_without_a_turn_anchor(user):
    control = TurnControl()
    call(user, [{"title": "A"}, {"title": "B"}], control=control)
    call(user, [{"title": "A"}, {"title": "B"}], control=control)
    assert titles(user) == ["A", "B"]


def test_database_failure_part_way(user, monkeypatch):
    real = records_data.LocalData().run_turn_create

    def flaky(user_id, key, operation, payload, execute, claimed):
        if payload["title"] == "B":
            raise sqlite3.OperationalError("secret detail")
        return real(user_id, key, operation, payload, execute, claimed)

    records_data.patch_port(monkeypatch, "run_turn_create", flaky)
    result = call(user, [{"title": "A"}, {"title": "B"}, {"title": "C"}])
    assert result["added_count"] == 2
    assert result["failed"][0]["reason"] == "Could not be saved."
    assert "secret detail" not in json.dumps(result)
    assert titles(user) == ["A", "C"]


def test_blocked_while_regenerating_without_a_turn_to_key_on(user):
    result = call(user, [{"title": "A"}], control=TurnControl(allow_writes=False))
    assert "error" in result
    assert titles(user) == []


def regenerate(anchor=4):
    return TurnControl(conversation_id=1, turn_anchor=anchor, allow_writes=False)


def test_regenerate_reuses_tasks_still_there_and_re_adds_undone_ones(user):
    first = call(user, [{"title": "Bring eggs"}, {"title": "Eat eggs"}, {"title": "Go to gym"}])
    ids = [task["task_id"] for task in first["added"]]

    again = call(user, [{"title": "Bring eggs"}, {"title": "Eat eggs"}, {"title": "Go to gym"}],
                 request="r2", control=regenerate())
    assert [task["task_id"] for task in again["added"]] == ids, "nothing doubled"
    assert titles(user) == ["Bring eggs", "Eat eggs", "Go to gym"]

    # The user pressed Undo on two of them, then Regenerate.
    assert records_data.delete_task(user, ids[0])
    assert records_data.delete_task(user, ids[2])
    redone = call(user, [{"title": "Bring eggs"}, {"title": "Eat eggs"}, {"title": "Go to gym"}],
                  request="r3", control=regenerate())
    assert redone["added_count"] == 3 and redone["status"] == "📌 Tasks added"
    assert redone["added"][1]["task_id"] == ids[1]
    assert titles(user) == ["Bring eggs", "Eat eggs", "Go to gym"]


def test_regenerate_may_add_but_never_change_or_delete(user):
    [task] = call(user, [{"title": "Keep"}])["added"]
    control = regenerate()
    for name, args in [
        ("complete_task", {"task_id": task["task_id"]}),
        ("delete_task", {"task_id": task["task_id"]}),
        ("update_task", {"task_id": task["task_id"], "due_at_local": "2099-01-01"}),
    ]:
        result = dispatch_tool_call(name, args, user, user_message="m", history=[],
                                    confirmation_token="t", idempotency_key="k",
                                    control=control).response
        assert result["error"].startswith("Changes are blocked"), name
    assert [t["title"] for t in records_data.get_tasks(user)] == ["Keep"]
    assert records_data.get_tasks(user)[0]["completed"] is False


def test_regenerate_re_adds_an_undone_note_and_memory(user):
    def save(name, control):
        return dispatch_tool_call(name, {"title": "Pet", "content": "Dog"}, user,
                                  user_message="m", history=[], confirmation_token="t",
                                  idempotency_key="k", control=control).response

    original = TurnControl(conversation_id=1, turn_anchor=4)
    note = save("save_note", original)
    memory = save("save_memory", original)
    assert save("save_note", regenerate())["note_id"] == note["note_id"]
    records_data.delete_note(user, note["note_id"])
    records_data.delete_memory(user, memory["memory_id"])

    again_note = save("save_note", regenerate())
    again_memory = save("save_memory", regenerate())
    assert again_note["status"] == "📝 Note added"
    assert again_memory["status"] == "🧠 Memory saved"
    assert [n["title"] for n in records_data.search_notes(user, "")] == ["Pet"]


def test_users_are_separate(user):
    other = make_user("other_user", "correct-horse")
    call(user, [{"title": "A"}])
    assert titles(other) == []


def test_prompt_directs_lists_to_create_tasks():
    assert "create_tasks" in agent_prompt("tasks")
    assert "create_tasks" in gemini_chat.SYSTEM_INSTRUCTION


def test_prompt_keeps_the_reply_short_because_the_card_lists_the_tasks():
    prompt = " ".join(agent_prompt("tasks").split())
    assert "do not list the added tasks" in prompt
    assert "each task that was not added with its reason" in prompt


def test_prompt_puts_the_count_after_the_label_so_it_reads_as_one_line():
    # Seen live: "📌 Tasks added Added 3 tasks." The label and a sentence ran together.
    prompt = " ".join(agent_prompt("tasks").split())
    assert '"📌 Tasks added: 3, listed below."' in prompt
    assert "<status label> Added 3 tasks." not in prompt
    assert "<status label>: 3, listed below." in prompt
