"""Every write tool puts what it changed in its result, and in the turn's list."""

import pytest

from backend.chat import db
from backend.llm.gemini_chat import dispatch_tool_call
from backend.llm.turn_control import TurnControl
from tests.chat.test_books_agent import DUNE, fresh_cache, on  # noqa: F401
from tests.chat.test_supervisor import user  # noqa: F401
from backend.orchestrator.records_client import client


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "A")["id"]


def call(user_id, name, args, control, message="do it"):
    return dispatch_tool_call(name, args, user_id, user_message=message, history=[],
                              confirmation_token="t", control=control).response


def test_a_note_added_changed_and_deleted(user, chat):
    control = TurnControl(conversation_id=chat)
    added = call(user, "save_note", {"title": "Boiler", "content": "serviced"}, control)
    assert added["changes"] == ['Note "Boiler" added']
    note_id = added["note_id"]
    control.seen_ids.setdefault("note_id", set()).add(note_id)
    edited = call(user, "update_note",
                  {"note_id": note_id, "title": "Boiler service", "content": "serviced twice"},
                  control)
    assert edited["changes"] == ['Note "Boiler service": title "Boiler" → "Boiler service"; '
                                 "text changed"]
    deleted = call(user, "delete_note", {"note_id": note_id}, control)
    assert "changes" not in deleted  # its fixed reply already names the note
    assert control.changes == [*added["changes"], *edited["changes"]]


def test_a_task_added_and_its_deadline_changed(user, chat):
    control = TurnControl(conversation_id=chat)
    added = call(user, "create_task", {"title": "Pay rent", "due_at_local": "2026-12-24 10:00"},
                 control)
    [line] = added["changes"]
    assert line.startswith('Task "Pay rent" added, due ') and "24" in line
    control.seen_ids.setdefault("task_id", set()).add(added["task_id"])
    moved = call(user, "update_task",
                 {"task_id": added["task_id"], "due_at_local": "2026-12-26 10:00"}, control)
    [line] = moved["changes"]
    assert line.startswith('Task "Pay rent": deadline ') and "→" in line and "26" in line


def test_a_task_renamed(user, chat):
    control = TurnControl(conversation_id=chat)
    added = call(user, "create_task", {"title": "Gym"}, control)
    control.seen_ids.setdefault("task_id", set()).add(added["task_id"])
    renamed = call(user, "update_task", {"task_id": added["task_id"], "title": "Swimming"}, control)
    assert renamed["changes"] == ['Task "Swimming": title "Gym" → "Swimming"']
    both = call(user, "update_task", {"task_id": added["task_id"], "title": "Swim club",
                                      "due_at_local": "2099-12-26 10:00"}, control)
    [line] = both["changes"]
    assert 'title "Swimming" → "Swim club"; deadline none → ' in line
    same = call(user, "update_task", {"task_id": added["task_id"], "title": "Swim club"}, control)
    assert not same.get("changes") and len(control.changes) == 3


def test_clearing_adds_no_line(user, chat):
    control = TurnControl(conversation_id=chat)
    cleared = call(user, "clear_notes", {}, control)
    assert "changes" not in cleared and control.changes == []


def test_a_blocked_write_has_no_changes(user, chat):
    control = TurnControl(conversation_id=chat, allow_writes=False)
    result = call(user, "update_note", {"note_id": 1, "title": "x", "content": "y"}, control)
    assert "error" in result and "changes" not in result and control.changes == []


def test_a_tracker_draft_and_a_correction_are_listed(user, chat):
    control = TurnControl(conversation_id=chat)
    made = call(user, "propose_tracker_record",
                {"category": "food", "note": "momo", "amounts": [{"amount": 500, "unit": "npr"}]},
                control, "500 npr on momo")
    assert made["changes"] == ["Record draft: momo (food), Rs 500, "
                               + made["changes"][0].rsplit(", ", 1)[1]]
    fixed = call(user, "correct_tracker_record", {"date": "2026-12-01"}, control,
                 "it was on 2026-12-01")
    assert fixed["changes"][0].startswith("momo (food): day ")
    assert len(control.changes) == 2


def test_a_book_change_reads_the_old_values(user, chat, on):
    book = client().book_create(user, DUNE, "seed", chat)
    control = TurnControl(conversation_id=chat)
    call(user, "list_books", {}, control)
    result = call(user, "update_book", {"book_id": book["id"], "rating": 5}, control)
    assert result["before"]["title"] == DUNE["title"]
    assert result["changes"] == [f'Book draft "{DUNE["title"]}": rating '
                                 f'{DUNE.get("rating") or "none"} → 5']
    deleted = call(user, "delete_book", {"book_id": book["id"]}, control)
    assert deleted["changes"] == [f'Book "{DUNE["title"]}": delete card ready']
