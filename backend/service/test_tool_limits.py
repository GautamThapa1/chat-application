"""Too many tool calls must not fail the whole reply."""

import pytest

from backend.service import db, memory_store
from tests.service import test_supervisor as sup
from tests.service.test_defect_fixes import part_call, part_text, response, run

NOT_ALL_RUN = "Some actions were not run"


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "limit.db"))
    monkeypatch.setenv("DATABASE_KEY", "limit-test-key")
    monkeypatch.setenv("AGENT_CHECKPOINTS", "0")
    monkeypatch.setenv("AGENT_MODE", "single")
    db.init_db()
    return db.register_user("limit_user", "correct-horse")


def notes(start, stop):
    return [part_call("save_note", title=f"N{n:02}", content="c") for n in range(start, stop)]


def stored(user_id):
    return len(db.search_notes(user_id, ""))


def test_calls_over_the_limit_are_not_run_and_can_be_sent_again(user):
    events, reply, _ = run(
        [response(*notes(0, 20))],
        [response(*notes(8, 16)), response(*notes(16, 20)),
         response(part_text("Saved 20."))],
        user_id=user,
    )
    assert stored(user) == 20
    assert reply == "Saved 20."
    assert len([e for e in events if e[0] == "tool_result"]) == 20


def test_the_reply_says_so_when_calls_are_never_sent_again(user):
    _, reply, _ = run(
        [response(*notes(0, 10))], [response(part_text("Saved some."))], user_id=user)
    assert stored(user) == 8
    assert reply.startswith("Saved some.\n\n" + NOT_ALL_RUN)


def test_memories_over_the_limit(user):
    calls = [part_call("save_memory", title=f"M{n}", content="c") for n in range(9)]
    _, reply, _ = run([response(*calls)], [response(part_text("Done."))], user_id=user)
    assert memory_store.list_memories(user)[1] == 8
    assert NOT_ALL_RUN in reply


def test_running_out_of_rounds_ends_the_reply(user):
    rounds = [response(*notes(n, n + 1)) for n in range(1, 6)]
    _, reply, _ = run(
        [response(*notes(0, 1))], [*rounds, response(part_text("Saved five."))],
        user_id=user)
    assert stored(user) == 5  # the sixth round is not run
    assert reply.startswith("Saved five.\n\n" + NOT_ALL_RUN)


def test_a_later_specialist_without_rounds_left_still_answers(user, monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "supervisor")

    def one(n):
        return sup.response(sup.call("save_note", title=f"N{n}", content="c"))

    models = sup.Models(
        streams=[
            [sup.response(sup.call("transfer_to_notes", instruction="notes"),
                          sup.call("transfer_to_tasks", instruction="task"))],
            [one(0)],
            [sup.response(sup.call("create_task", title="x"))],
        ],
        replies=[one(1), one(2), one(3), one(4), sup.response(sup.text("Notes saved.")),
                 sup.response(sup.text("No room for the task."))],
    )
    reply, _ = sup.turn(user, models)
    assert stored(user) == 5 and db.get_tasks(user) == []
    assert reply.startswith("Notes saved.\n\nNo room for the task.\n\n" + NOT_ALL_RUN)


def test_the_warning_comes_before_a_confirmation_prompt(user):
    calls = [part_call("clear_notes"), *notes(0, 9)]
    _, reply, _ = run([response(*calls)], [response(part_text("Careful."))], user_id=user)
    assert stored(user) == 7
    assert reply.index(NOT_ALL_RUN) < reply.index("To confirm deleting all notes")
    assert reply.endswith("`.")
