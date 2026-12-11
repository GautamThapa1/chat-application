"""Creates are keyed on the turn slot, so a rerun revises its own items."""

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db, memory_store, text_items
from backend.llm import gemini_chat
from backend.llm.turn_control import TurnControl


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "creates.db"))
    monkeypatch.setenv("DATABASE_KEY", "creates-test-key")
    db.init_db()
    user = make_user("creates_user", "correct-horse")
    return user, db.create_conversation(user, "Creates")["id"]


def control(chat, anchor=5, prompt="save it", mode="message"):
    seed = db.turn_seed(chat[0], chat[1], anchor, prompt, [], mode)
    return TurnControl(conversation_id=chat[1], turn_anchor=anchor, create_seed=seed)


def call(chat, name, args, ctl):
    return gemini_chat.dispatch_tool_call(
        name, args, chat[0], user_message="", history=[],
        confirmation_token="", control=ctl,
    )


def note(title, content):
    return {"title": title, "content": content}


def notes(chat):
    return text_items.list_items(text_items.NOTE, chat[0])[0]


def tasks(chat):
    return db.get_tasks(chat[0])


def test_rerun_with_new_wording_revises_the_note(chat):
    call(chat, "save_note", note("Milk", "buy milk"), control(chat))
    first = notes(chat)
    call(chat, "save_note", note("Milk list", "buy oat milk"), control(chat))
    after = notes(chat)
    assert len(after) == 1
    assert after[0]["title"] == "Milk list"
    assert after[0]["content"] == "buy oat milk"
    assert after[0]["id"] == first[0]["id"]


def test_rerun_revises_the_task_title_and_deadline(chat):
    call(chat, "create_task", {"title": "Call Sam", "due_at_local": "2030-01-01 09:00"},
         control(chat))
    first = tasks(chat)
    result = call(chat, "create_task",
                  {"title": "Phone Sam", "due_at_local": "2030-02-02 10:00"}, control(chat))
    after = tasks(chat)
    assert len(after) == 1
    assert after[0]["id"] == first[0]["id"]
    assert after[0]["title"] == "Phone Sam"
    assert after[0]["due_at_utc"] != first[0]["due_at_utc"]
    assert "2030-02-02" in after[0]["due_at_utc"]
    assert result.response["title"] == "Phone Sam"
    assert result.response["task_id"] == first[0]["id"]


def test_rerun_with_new_wording_revises_the_memory(chat):
    call(chat, "save_memory", note("Diet", "likes tea"), control(chat))
    first = memory_store.list_memories(chat[0])[0]
    call(chat, "save_memory", note("Drinks", "likes green tea"), control(chat))
    after = memory_store.list_memories(chat[0])[0]
    assert len(after) == 1
    assert after[0]["id"] == first[0]["id"]
    assert (after[0]["title"], after[0]["content"]) == ("Drinks", "likes green tea")


def test_undone_item_comes_back_with_the_new_wording(chat):
    call(chat, "save_note", note("Milk", "buy milk"), control(chat))
    db.delete_note_idempotent(chat[0], notes(chat)[0]["id"], "undo-1")
    assert notes(chat) == []
    call(chat, "save_note", note("Milk list", "buy oat milk"), control(chat))
    after = notes(chat)
    assert len(after) == 1
    assert after[0]["content"] == "buy oat milk"


def test_second_create_in_one_turn_is_a_new_item(chat):
    ctl = control(chat)
    call(chat, "save_note", note("A", "a"), ctl)
    call(chat, "save_note", note("B", "b"), ctl)
    assert len(notes(chat)) == 2


def test_same_create_twice_in_one_turn_makes_one_item(chat):
    ctl = control(chat)
    one = call(chat, "save_note", note("A", "a"), ctl)
    two = call(chat, "save_note", note("A", "a"), ctl)
    assert len(notes(chat)) == 1
    assert one.response["note_id"] == two.response["note_id"]


def test_rerun_in_a_different_order_leaves_no_duplicate(chat):
    first = control(chat)
    call(chat, "save_note", note("A", "a"), first)
    call(chat, "save_note", note("B", "b"), first)
    second = control(chat)
    call(chat, "save_note", note("B", "b"), second)
    call(chat, "save_note", note("A", "a"), second)
    after = notes(chat)
    assert len(after) == 2
    assert {n["title"] for n in after} == {"A", "B"}


def test_bulk_rerun_revises_in_order(chat):
    call(chat, "create_tasks", {"tasks": [{"title": "t1"}, {"title": "t2"}]}, control(chat))
    call(chat, "create_tasks", {"tasks": [{"title": "t1 new"}, {"title": "t2 new"}]},
         control(chat))
    assert sorted(t["title"] for t in tasks(chat)) == ["t1 new", "t2 new"]


def test_another_anchor_makes_a_new_item(chat):
    call(chat, "save_note", note("A", "a"), control(chat, 5))
    call(chat, "save_note", note("A", "a"), control(chat, 6))
    assert len(notes(chat)) == 2


def test_a_different_message_on_the_same_anchor_makes_new_items(chat):
    call(chat, "save_note", note("Boiler", "service due"), control(chat, prompt="boiler"))
    call(chat, "save_note", note("Dentist", "Tuesday"), control(chat, prompt="dentist"))
    assert sorted(n["title"] for n in notes(chat)) == ["Boiler", "Dentist"]


def test_resending_the_same_message_after_a_failure_revises(chat):
    call(chat, "save_note", note("Boiler", "service due"), control(chat, prompt="boiler"))
    call(chat, "save_note", note("Boiler note", "service is due"), control(chat, prompt="boiler"))
    after = notes(chat)
    assert len(after) == 1 and after[0]["title"] == "Boiler note"


def test_regenerate_and_edit_reuse_the_turns_seed(chat):
    first = db.turn_seed(chat[0], chat[1], 5, "original", [], "message")
    for mode in ("edit", "regenerate"):
        assert db.turn_seed(chat[0], chat[1], 5, "other words", [], mode) == first
    assert db.turn_seed(chat[0], chat[1], 5, "other words", [], "message") != first


def test_an_edit_with_no_stored_seed_stores_one(chat):
    seed = db.turn_seed(chat[0], chat[1], 9, "text", [], "edit")
    assert db.turn_seed(chat[0], chat[1], 9, "different", [], "regenerate") == seed


def test_other_mismatches_still_conflict(chat):
    user = chat[0]
    db.run_idempotent_request(user, "plain-key", "save_note", {"a": 1}, lambda c: {"id": 1})
    with pytest.raises(db.IdempotencyConflict):
        db.run_idempotent_request(user, "plain-key", "save_note", {"a": 2}, lambda c: {"id": 1})
    key = "turn:abc"
    db.run_idempotent_request(user, key, "save_note", {"a": 1}, lambda c: {"id": 1})
    with pytest.raises(db.IdempotencyConflict):
        db.run_idempotent_request(user, key, "save_memory", {"a": 2}, lambda c: {"id": 1})


def test_a_refused_call_uses_no_slot(chat):
    ctl = control(chat)
    refused = call(chat, "save_note", {"title": "", "content": ""}, ctl)
    assert "error" in refused.response
    assert ctl.create_slots == {}


# ---- resending the exact prompt after a stopped reply --------------------- #
def stopped_turn(chat, prompt="save the boiler note"):
    """Turn 1: saves a note, then Stop saves the partial reply. Returns U's id."""
    user, cid = chat
    anchor = db.turn_anchor(user, cid)
    ctl = control(chat, anchor, prompt)
    call(chat, "save_note", note("Boiler", "service due"), ctl)
    db.save_conversation(user, cid, prompt, "Partial", request_id="r1", stop_save=True)
    return anchor


def resend(chat, prompt, title, content):
    """A new message turn built like chat_service._prepare_turn builds it."""
    user, cid = chat
    anchor = db.turn_anchor(user, cid)
    create_anchor = db.create_anchor(user, cid, prompt, anchor)
    seed = db.turn_seed(user, cid, create_anchor, prompt, [], "message")
    ctl = TurnControl(conversation_id=cid, turn_anchor=anchor,
                      create_anchor=create_anchor, create_seed=seed)
    call(chat, "save_note", note(title, content), ctl)


def test_stop_save_records_the_user_message_on_its_claim(chat):
    user, cid = chat
    stopped_turn(chat)
    conn = db.get_connection()
    try:
        row = conn.execute(
            """SELECT kind, user_message_id FROM conversation_response_requests
                WHERE conversation_id = ? AND request_id = 'r1'""", (cid,)).fetchone()
        first_user = conn.execute(
            "SELECT MIN(message_id) FROM messages WHERE conversation_id = ?",
            (cid,)).fetchone()[0]
    finally:
        conn.close()
    assert row["kind"] == "stopped"
    assert row["user_message_id"] == first_user


def test_resending_a_stopped_prompt_revises_its_items(chat):
    stopped_turn(chat)
    resend(chat, "save the boiler note", "Boiler service", "service is due")
    after = notes(chat)
    assert len(after) == 1 and after[0]["title"] == "Boiler service"


def test_another_message_after_a_stop_makes_new_items(chat):
    stopped_turn(chat)
    resend(chat, "save the dentist note", "Dentist", "Tuesday")
    assert sorted(n["title"] for n in notes(chat)) == ["Boiler", "Dentist"]


def test_resend_after_a_finished_reply_makes_new_items(chat):
    user, cid = chat
    anchor = db.turn_anchor(user, cid)
    call(chat, "save_note", note("Boiler", "service due"),
         control(chat, anchor, "save the boiler note"))
    db.save_conversation(user, cid, "save the boiler note", "Done", request_id="r1")
    resend(chat, "save the boiler note", "Boiler again", "service due")
    assert len(notes(chat)) == 2


def test_create_anchor_needs_the_stopped_reply_to_be_last(chat):
    user, cid = chat
    stopped_turn(chat)
    db.save_conversation(user, cid, "later", "reply", request_id="r2")
    anchor = db.turn_anchor(user, cid)
    assert db.create_anchor(user, cid, "save the boiler note", anchor) == anchor


def test_a_blank_prompt_never_reuses_a_stopped_anchor(chat):
    user, cid = chat
    db.save_conversation(user, cid, "  ", "Partial", request_id="r1", stop_save=True)
    anchor = db.turn_anchor(user, cid)
    assert db.create_anchor(user, cid, "  ", anchor) == anchor


def prepared_control(chat, mode, **fields):
    """A TurnControl built from what chat_service._prepare_turn returns."""
    from backend.generated import chat_pb2
    from backend.chat import chat_service

    user, cid = chat
    request = chat_pb2.ChatTurnRequest(conversation_id=cid, request_id="x", **fields)
    _, _, _, _, anchor, create_anchor, seed, _ = chat_service._prepare_turn(
        request, user, mode)
    return TurnControl(
        allow_writes=mode != "regenerate", conversation_id=cid, turn_anchor=anchor,
        create_anchor=create_anchor, create_seed=seed, editing=mode == "edit")


def resent_turn(chat, prompt="save the boiler note"):
    """A stopped turn, then its exact prompt resent and saved. Returns the new
    user and assistant message ids."""
    user, cid = chat
    stopped_turn(chat, prompt)
    ctl = prepared_control(chat, "message", message=prompt)
    call(chat, "save_note", note("Boiler service", "service is due"), ctl)
    db.save_conversation(user, cid, prompt, "Saved it.", request_id="r2")
    ids = [m["id"] for m in db.get_conversation_messages(user, cid)]
    assert len(notes(chat)) == 1
    return ids[-2], ids[-1]


def test_regenerating_a_resent_turn_returns_its_items(chat):
    _, assistant = resent_turn(chat)
    ctl = prepared_control(chat, "regenerate", assistant_message_id=assistant)
    call(chat, "save_note", note("Boiler reworded", "the service is due"), ctl)
    after = notes(chat)
    assert len(after) == 1 and after[0]["title"] == "Boiler reworded"


def test_editing_a_resent_message_revises_its_items(chat):
    user_message, _ = resent_turn(chat)
    ctl = prepared_control(
        chat, "edit", message_id=user_message, message="save the boiler note please")
    call(chat, "save_note", note("Boiler edited", "service due soon"), ctl)
    after = notes(chat)
    assert len(after) == 1 and after[0]["title"] == "Boiler edited"


def test_a_different_message_on_a_resent_anchor_goes_back_to_its_own(chat):
    user, cid = chat
    stopped_turn(chat)
    anchor = db.turn_anchor(user, cid)
    db.turn_keys(user, cid, anchor, "save the boiler note", [], "message", 0)
    seed, create_at = db.turn_keys(user, cid, anchor, "something else", [], "message", None)
    assert create_at == anchor
    assert db.turn_keys(user, cid, anchor, "x", [], "regenerate") == (seed, anchor)


# ---- a rerun never silently overwrites (final review) --------------------- #
def rerun(chat, ctl, mode="regenerate"):
    """A fresh TurnControl for the same turn, as a regenerate builds it."""
    return TurnControl(allow_writes=mode != "regenerate", conversation_id=chat[1],
                       turn_anchor=ctl.turn_anchor, create_seed=ctl.create_seed)


def test_a_rerun_with_fewer_items_keeps_the_others(chat):
    first = control(chat, prompt="p")
    call(chat, "save_note", note("Groceries", "eggs"), first)
    call(chat, "save_note", note("Boiler", "due"), first)
    result = call(chat, "save_note", note("Boiler", "due"), rerun(chat, first))
    assert sorted(n["title"] for n in notes(chat)) == ["Boiler", "Groceries"]
    assert result.response["status"] == "📝 Note added"


def test_a_sidebar_edit_survives_a_regenerate(chat):
    first = control(chat, prompt="p")
    call(chat, "save_note", note("Milk", "buy milk"), first)
    note_id = notes(chat)[0]["id"]
    db.update_note(chat[0], note_id, "Milk", "buy milk AND my own notes")
    result = call(chat, "save_note", note("Milk list", "buy milk"), rerun(chat, first))
    after = {n["id"]: n for n in notes(chat)}
    assert after[note_id]["content"] == "buy milk AND my own notes"
    assert len(after) == 2
    assert result.response["status"] == "📝 Note added"
    assert result.response["note_id"] != note_id


def test_an_edit_to_a_different_request_is_an_undoable_update(chat):
    first = control(chat, prompt="remember peanuts")
    call(chat, "save_memory", note("Allergy", "allergic to peanuts"), first)
    edited = control(chat, prompt="remember birthday", mode="edit")
    result = call(chat, "save_memory", note("Birthday", "birthday May 3"), edited)
    assert result.response["status"] == "🧠 Memory updated"
    assert "added" not in result.response["status"]
    assert result.browser["undo"]["before"] == {
        "title": "Allergy", "content": "allergic to peanuts"}
    assert result.browser["undo"]["after"] == {
        "title": "Birthday", "content": "birthday May 3"}


def test_a_revision_reads_as_an_update_with_before(chat):
    call(chat, "save_note", note("Milk", "buy milk"), control(chat))
    note_id = notes(chat)[0]["id"]
    result = call(chat, "save_note", note("Milk list", "buy oat milk"), control(chat))
    assert result.response["status"] == "📝 Note updated"
    assert result.response["note_id"] == note_id
    assert result.browser["undo"]["before"] == {"title": "Milk", "content": "buy milk"}


def test_a_task_revision_reads_as_an_update_with_before(chat):
    call(chat, "create_task", {"title": "Call Sam", "due_at_local": "2030-01-01 09:00"},
         control(chat))
    result = call(chat, "create_task",
                  {"title": "Phone Sam", "due_at_local": "2030-02-02 10:00"}, control(chat))
    assert result.response["status"] == "📅 Task deadline updated"
    before = result.browser["undo"]["before"]
    assert before["title"] == "Call Sam" and "2030-01-01" in before["due_at_utc"]


def test_a_ticked_task_is_not_revised(chat):
    call(chat, "create_task", {"title": "Call Sam", "due_at_local": ""}, control(chat))
    task_id = tasks(chat)[0]["id"]
    db.complete_task(chat[0], task_id)
    result = call(chat, "create_task", {"title": "Phone Sam", "due_at_local": ""},
                  control(chat))
    assert result.response["status"] == "📌 Task added"
    assert {t["title"] for t in tasks(chat)} == {"Call Sam", "Phone Sam"}


def test_a_rerun_never_revises_an_item_it_already_returned(chat):
    first = control(chat)
    call(chat, "save_note", note("A", "a"), first)
    call(chat, "save_note", note("B", "b"), first)
    again = rerun(chat, first)
    call(chat, "save_note", note("B", "b"), again)      # slot 0 -> B (slot 1)
    call(chat, "save_note", note("C", "c"), again)      # slot 1 holds B: claimed
    assert sorted(n["title"] for n in notes(chat)) == ["A", "B", "C"]


def test_the_same_call_twice_after_an_exact_match_stays_one_item(chat):
    first = control(chat)
    call(chat, "save_note", note("A", "a"), first)
    call(chat, "save_note", note("B", "b"), first)
    again = rerun(chat, first)
    one = call(chat, "save_note", note("B", "b"), again)
    two = call(chat, "save_note", note("B", "b"), again)
    assert one.response["note_id"] == two.response["note_id"]
    assert sorted(n["title"] for n in notes(chat)) == ["A", "B"]


def test_a_bulk_revision_is_listed_as_updated_with_before(chat):
    call(chat, "create_tasks", {"tasks": [{"title": "t1"}]}, control(chat))
    result = call(chat, "create_tasks", {"tasks": [{"title": "t1 new"}]}, control(chat))
    assert result.response["added"] == []
    assert [t["title"] for t in result.response["updated"]] == ["t1 new"]
    shown = result.browser["updated"][0]
    assert shown["undo"]["before"]["title"] == "t1"
    assert shown["undo"]["after"]["title"] == "t1 new"



def test_an_unreadable_deadline_uses_no_slot(chat):
    ctl = control(chat)
    refused = call(chat, "create_task", {"title": "x", "due_at_local": "not a date"}, ctl)
    assert "error" in refused.response
    assert ctl.create_slots == {} and ctl.create_keys == {}
    bulk = call(chat, "create_tasks",
                {"tasks": [{"title": "y", "due_at_local": "not a date"}]}, ctl)
    assert bulk.response["failed_count"] == 1
    assert ctl.create_slots == {} and ctl.create_keys == {}


def test_repeat_after_a_sidebar_edit_returns_the_edited_note(chat):
    first = control(chat, prompt="p")
    call(chat, "save_note", note("Milk", "buy milk"), first)
    note_id = notes(chat)[0]["id"]
    db.update_note(chat[0], note_id, "Milk edited", "my own text")
    result = call(chat, "save_note", note("Milk", "buy milk"), rerun(chat, first))
    assert result.response["note_id"] == note_id
    assert result.response["title"] == "Milk edited"
    assert result.response["status"] == "📝 Note added"
    assert result.browser["changed_since"] is True
    assert result.browser["content"] == "my own text"
    assert "changed_since" not in result.response
    assert len(notes(chat)) == 1


def test_repeat_of_a_ticked_task_returns_it_done(chat):
    first = control(chat, prompt="p")
    args = {"title": "Call Sam", "due_at_local": ""}
    call(chat, "create_task", args, first)
    db.complete_task(chat[0], tasks(chat)[0]["id"])
    result = call(chat, "create_task", args, rerun(chat, first))
    assert result.response["completed"] is True
    assert result.response["status"] == "📌 Task added"
    assert result.browser["changed_since"] is True
    assert "changed_since" not in result.response
    assert len(tasks(chat)) == 1


def test_repeat_of_an_unchanged_item_has_no_flag(chat):
    first = control(chat, prompt="p")
    call(chat, "save_note", note("Milk", "buy milk"), first)
    result = call(chat, "save_note", note("Milk", "buy milk"), rerun(chat, first))
    assert "changed_since" not in (result.browser or {})
    assert result.response["title"] == "Milk"


def test_a_bulk_repeat_of_a_ticked_task_is_marked_in_the_browser_only(chat):
    first = control(chat, prompt="p")
    items = {"tasks": [{"title": "Call Sam"}, {"title": "Pay rent"}]}
    call(chat, "create_tasks", items, first)
    db.complete_task(chat[0], tasks(chat)[0]["id"])
    result = call(chat, "create_tasks", items, rerun(chat, first))
    assert [t.get("changed_since") for t in result.browser["added"]] == [True, None]
    assert "changed_since" not in str(result.response)
    assert result.response["added_count"] == 2
    assert len(tasks(chat)) == 2


def test_a_bulk_repeat_of_a_ticked_task_tells_the_model_it_is_done(chat):
    first = control(chat, prompt="p")
    items = {"tasks": [{"title": "Call Sam"}, {"title": "Pay rent"}]}
    call(chat, "create_tasks", items, first)
    db.complete_task(chat[0], tasks(chat)[0]["id"])
    result = call(chat, "create_tasks", items, rerun(chat, first))
    assert [t.get("completed") for t in result.response["added"]] == [True, None]
