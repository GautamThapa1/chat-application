"""Delete-all confirmations: one per reply, and always at the end of it."""

import pytest

from backend.service import db, gemini_chat
from tests.service import test_supervisor as sup
from tests.service.test_defect_fixes import part_call, part_text, response, run

PATTERNS = {
    "notes": gemini_chat._CLEAR_CONFIRMATION_PATTERN,
    "tasks": gemini_chat._CLEAR_TASKS_CONFIRMATION_PATTERN,
}
ORDERS = [("notes", "tasks"), ("tasks", "notes")]


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "confirm.db"))
    monkeypatch.setenv("DATABASE_KEY", "confirm-test-key")
    monkeypatch.setenv("AGENT_CHECKPOINTS", "0")
    db.init_db()
    return db.register_user("confirm_user", "correct-horse")


def check_one_request(reply, first, other):
    assert reply.count("confirm clear ") == 1
    assert PATTERNS[first].search(reply), reply
    assert "one delete-all at a time" in reply
    assert f"delete all {other}" in reply


@pytest.mark.parametrize("first, other", ORDERS)
def test_single_agent_asks_for_one_delete_all(user, monkeypatch, first, other):
    monkeypatch.setenv("AGENT_MODE", "single")
    _, reply, _ = run(
        [response(part_call(f"clear_{first}"), part_call(f"clear_{other}"))],
        [response(part_text("This cannot be undone."))],
        user_id=user,
    )
    assert reply.startswith("This cannot be undone.")
    check_one_request(reply, first, other)


@pytest.mark.parametrize("first, other", ORDERS)
def test_two_specialists_ask_for_one_delete_all(user, monkeypatch, first, other):
    monkeypatch.setenv("AGENT_MODE", "supervisor")
    models = sup.Models(
        streams=[
            [sup.response(sup.call(f"transfer_to_{first}", instruction="clear"),
                          sup.call(f"transfer_to_{other}", instruction="clear"))],
            [sup.response(sup.call(f"clear_{first}"))],
            [sup.response(sup.call(f"clear_{other}"))],
        ],
        replies=[
            sup.response(sup.text("First part.")),
            sup.response(sup.text(f"Type confirm clear {other} now.")),
        ],
    )
    reply, _ = sup.turn(user, models)
    assert reply.startswith("First part.")
    check_one_request(reply, first, other)


@pytest.mark.parametrize("kind, other", ORDERS)
def test_the_prompt_stays_last_when_another_specialist_follows(
        user, monkeypatch, kind, other):
    monkeypatch.setenv("AGENT_MODE", "supervisor")
    work = (sup.call("create_task", title="x") if other == "tasks"
            else sup.call("save_note", title="x", content="y"))
    models = sup.Models(
        streams=[
            [sup.response(sup.call(f"transfer_to_{kind}", instruction="clear"),
                          sup.call(f"transfer_to_{other}", instruction="add"))],
            [sup.response(sup.call(f"clear_{kind}"))],
            [sup.response(work)],
        ],
        replies=[sup.response(sup.text("Careful.")), sup.response(sup.text("Added x."))],
    )
    reply, _ = sup.turn(user, models)
    assert reply.startswith("Careful.\n\nAdded x.\n\nTo confirm deleting all")
    assert PATTERNS[kind].search(reply)
    assert "one delete-all" not in reply


def test_no_pending_record_for_the_refused_delete_all(user, monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "single")
    recorded = []
    monkeypatch.setattr(db, "create_pending_confirmation",
                        lambda _u, _c, action, _t: recorded.append(action))
    from backend.service.turn_control import TurnControl
    run([response(part_call("clear_notes"), part_call("clear_tasks"))],
        [response(part_text("Sure."))], user_id=user,
        control=TurnControl(conversation_id=1))
    assert recorded == ["clear_notes"]
