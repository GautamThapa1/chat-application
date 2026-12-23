"""Regression tests for defects found while investigating the app."""

from tests import records_data
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2
from backend import sqlcipher
from backend import internal_auth
from backend.chat import clear_cards, db
from backend.llm import gemini_chat
from backend.chat.chat_service import ChatServicer
from backend.chat.grpc_test_support import call_async
from backend.llm.fake_async import collect_turn
from backend.llm.fake_async import router_handoff
from backend.orchestrator.turns import build_http_options
from backend.llm.turn_control import TurnControl


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "fix.db"))
    monkeypatch.setenv("DATABASE_KEY", "defect-test-key")
    db.init_db()
    return make_user("fix_user", "correct-horse")


def dispatch(user_id, name, arguments, **kwargs):
    return gemini_chat.dispatch_tool_call(
        name, arguments, user_id, user_message="go", history=[],
        confirmation_token="token", **kwargs,
    ).response


def part_text(value):
    return types.Part(text=value)


def part_call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def response(*parts, finish=None):
    return SimpleNamespace(
        candidates=[SimpleNamespace(
            content=types.Content(role="model", parts=list(parts)), finish_reason=finish)],
        text="".join(part.text or "" for part in parts),
    )


def _after_tools(contents):
    """True for a model call that follows tool results."""
    return any(p.function_response for p in contents[-1].parts or [])


class Models:
    def __init__(self, first, replies=()):
        self.first, self.replies, self.configs = first, list(replies), []

    def count_tokens(self, **_):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        handoff = router_handoff(config, self.first)
        if handoff is not None:
            self.configs.append(config)
            yield handoff
            return
        self.configs.append(config)
        yield from [self.replies.pop(0)] if _after_tools(contents) else self.first

    def generate_content(self, *, model, contents, config):
        raise AssertionError("Unexpected non-streaming Gemini call")


def run(first, replies=(), user_id=1, **kwargs):
    models = Models(first, replies)
    events = collect_turn(
        "go", SimpleNamespace(models=models), "m", [], user_id, "req", **kwargs)
    saved = "".join(event[1] for event in events if event[0] in ("chunk", "final"))
    return events, saved, models


# ---- tool errors and task results ------------------------------------- #
@pytest.mark.parametrize("name", ["create_task", "update_task"])
def test_unparseable_deadline_is_returned_to_the_model(user, name):
    task = records_data.create_task(user, "existing")
    arguments = {"title": "t", "due_at_local": "sometime next month"}
    if name == "update_task":
        arguments = {"task_id": task, "due_at_local": "sometime next month"}

    result = dispatch(user, name, arguments)

    assert "ISO 8601" in result["error"]
    assert [t["title"] for t in records_data.get_tasks(user)] == ["existing"]


DEFAULT_TIME = " (no time given)"


def test_a_deadline_without_a_time_says_its_time_was_a_default(user):
    # Seen live: "pay rent by friday" showed "at 9:00 AM" as if the user said so.
    created = dispatch(user, "create_task", {"title": "rent", "due_at_local": "2099-12-01"})
    worded = dispatch(user, "create_task", {"title": "call", "due_at_local": "tomorrow"})
    moved = dispatch(user, "update_task",
                     {"task_id": created["task_id"], "due_at_local": "2099-12-02"})
    bulk = dispatch(user, "create_tasks", {"tasks": [
        {"title": "a", "due_at_local": "2099-12-03"},
        {"title": "b", "due_at_local": "2099-12-03T15:00"}]})

    assert created["due_at_local_display"] == "Dec 1, 2099 at 9:00 AM" + DEFAULT_TIME
    assert worded["due_at_local_display"].endswith("at 9:00 AM" + DEFAULT_TIME)
    assert moved["due_at_local_display"] == "Dec 2, 2099 at 9:00 AM" + DEFAULT_TIME
    assert [t["due_at_local_display"] for t in bulk["added"]] == [
        "Dec 3, 2099 at 9:00 AM" + DEFAULT_TIME, "Dec 3, 2099 at 3:00 PM"]


def test_a_deadline_with_a_time_has_no_default_note(user):
    for value in ("2099-12-01T09:00", "tomorrow at 9 AM", "2099-12-01 15:00"):
        result = dispatch(user, "create_task", {"title": value, "due_at_local": value})
        assert DEFAULT_TIME not in result["due_at_local_display"], value


def test_every_task_result_has_a_local_deadline_and_flags_the_past(user):
    created = dispatch(user, "create_task", {"title": "t", "due_at_local": "2099-12-01T09:00"})
    updated = dispatch(user, "update_task",
                       {"task_id": created["task_id"], "due_at_local": "2020-01-01T09:00"})
    listed = dispatch(user, "list_tasks", {})

    assert created["due_at_local_display"] == "Dec 1, 2099 at 9:00 AM"
    assert "warning" not in created
    assert updated["due_at_local_display"] == "Jan 1, 2020 at 9:00 AM"
    assert "past" in updated["warning"]
    assert listed["tasks"][0]["due_at_local_display"] == "Jan 1, 2020 at 9:00 AM"


def chat_turn(user, **extra):
    """A turn in a saved chat: deletes there make a card the user confirms."""
    chat = db.create_conversation(user, "chat")["id"]
    return chat, TurnControl(conversation_id=chat, **extra)


def stored_responses():
    return json.dumps([row["response_json"] for row in records_data.stored_answers()])


def test_delete_note_cannot_touch_another_user_or_a_memory(user):
    other = make_user("someone_else", "correct-horse")
    theirs = records_data.save_note(other, "Theirs", "private")
    chat, control = chat_turn(user)
    memory = dispatch(user, "save_memory", {"title": "Mine", "content": "kept"},
                      control=control, idempotency_key="m")["memory_id"]
    control.seen_ids.setdefault("note_id", set()).update({theirs, memory})

    for note_id in (theirs, memory):
        result = dispatch(user, "delete_note", {"note_id": note_id}, control=control,
                          idempotency_key=f"d{note_id}")
        assert result["error"] == "Note not found."
    assert clear_cards.list_cards(user, chat) == []
    assert [row["id"] for row in records_data.search_notes(other, "")] == [theirs]
    assert dispatch(user, "list_memories", {})["memories"]


def test_regenerate_cannot_delete_a_note(user):
    note = records_data.save_note(user, "Keep", "me")

    result = dispatch(user, "delete_note", {"note_id": note},
                      control=TurnControl(allow_writes=False))

    assert "error" in result
    assert [row["id"] for row in records_data.search_notes(user, "")] == [note]


@pytest.mark.parametrize("kind", ["note", "task"])
def test_cleared_items_leave_no_copy(user, kind):
    arguments = {"title": "SECRET", "content": "SECRET"} if kind == "note" else {"title": "SECRET"}
    dispatch(user, "save_note" if kind == "note" else "create_task", arguments, idempotency_key="k1")
    if kind == "note":
        records_data._items().clear("note", user, "k2")
    else:
        records_data._tasks().clear(user, "k2")
    assert "SECRET" not in stored_responses()


def test_long_lists_are_capped(user):
    for index in range(60):
        records_data.save_note(user, f"n{index}", "x" * 5000)

    result = dispatch(user, "list_notes", {})

    assert len(result["notes"]) == 50
    assert result["omitted"] == 10
    assert len(result["notes"][0]["content"]) < 2100


# ---- storage ----------------------------------------------------------- #
def test_later_connections_skip_passphrase_derivation(user, monkeypatch):
    db.get_connection().close()
    used = []
    real = sqlcipher.apply_key
    monkeypatch.setattr(sqlcipher, "apply_key",
                        lambda conn, key: used.append(key) or real(conn, key))

    db.get_connection().close()
    assert len(used) == 1 and used[0].startswith("x'")

    monkeypatch.setenv("DATABASE_KEY", "wrong-key")
    with pytest.raises(RuntimeError, match="DATABASE_KEY"):
        db.get_connection()


# ---- service handlers -------------------------------------------------- #
class Context:
    async def abort(self, code, message):
        raise ValueError(f"{code.name}: {message}")


@pytest.mark.parametrize(("method", "request_message"), [
    ("SaveConversation", chat_pb2.SaveConversationRequest(conversation_id=1, user_content="q")),
])
def test_service_rejects_blank_text(user, method, request_message):
    token = internal_auth._current_user.set(user)
    try:
        with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
            call_async(getattr(ChatServicer(), method), request_message, Context())
    finally:
        internal_auth._current_user.reset(token)


def list_conversations_error(user, request):
    token = internal_auth._current_user.set(user)
    try:
        with pytest.raises(ValueError) as caught:
            call_async(ChatServicer().ListConversations, request, Context())
    finally:
        internal_auth._current_user.reset(token)
    return str(caught.value)


def test_service_passes_on_input_errors_written_for_users(user):
    error = list_conversations_error(user, chat_pb2.ListConversationsRequest(limit=500))

    assert error == "INVALID_ARGUMENT: Limit must be between 1 and 100."


def test_service_hides_other_value_errors(user, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise ValueError("Legacy embedding for note 7 is malformed.")

    monkeypatch.setattr(db, "list_conversations", broken)
    error = list_conversations_error(user, chat_pb2.ListConversationsRequest())

    assert error == "INVALID_ARGUMENT: Invalid request."
    # Where it was raised, for debugging; not its message, which may quote user input.
    assert "ValueError at test_defect_fixes.py:" in caplog.text
    assert "Legacy embedding for note 7" not in caplog.text


@pytest.mark.parametrize("error", [
    db.IdempotencyConflict, db.ConfirmationInvalid,
])
def test_named_input_errors_are_shown_to_users(error):
    assert issubclass(error, db.InvalidInput)


def search_titles(user, keyword):
    token = internal_auth._current_user.set(user)
    try:
        response = call_async(ChatServicer().SearchConversations,
            chat_pb2.SearchConversationsRequest(keyword=keyword), Context())
    finally:
        internal_auth._current_user.reset(token)
    return [row.title for row in response.results]


def test_conversation_search_matches_titles_only(user, monkeypatch):
    garden = db.create_conversation(user, "Garden PLANS")
    db.save_conversation(user, garden["id"], "hello", "hi")
    other = db.create_conversation(user, "Cooking")
    db.save_conversation(user, other["id"], "my garden is big", "nice")
    db.create_conversation(user, "100% sure")
    db.create_conversation(user, "1000 sure")
    stranger = make_user("stranger", "correct-horse")
    db.create_conversation(stranger, "Garden secrets")

    assert search_titles(user, "garden") == ["Garden PLANS"]
    assert search_titles(user, " plans ") == ["Garden PLANS"]
    assert search_titles(user, "100%") == ["100% sure"]
    assert search_titles(user, "nothing here") == []


def test_conversation_search_needs_four_characters(user):
    token = internal_auth._current_user.set(user)
    try:
        with pytest.raises(ValueError, match="INVALID_ARGUMENT: .*at least 4 characters"):
            call_async(ChatServicer().SearchConversations,
                chat_pb2.SearchConversationsRequest(keyword=" abc "), Context())
    finally:
        internal_auth._current_user.reset(token)


# ---- agent replies ----------------------------------------------------- #
def test_text_around_tool_calls_is_kept_and_separated(user):
    events, saved, _ = run(
        [response(part_text("Looking."), part_call("list_notes"))],
        [response(part_text("Checking again."), part_call("list_notes")),
         response(part_text("Done."))],
        user_id=user,
    )

    assert saved == "Looking.\n\nChecking again.\n\nDone."


@pytest.mark.parametrize(("finish", "note"), [
    (types.FinishReason.MAX_TOKENS, "cut off"),
    (types.FinishReason.SAFETY, "stopped early"),
    (types.FinishReason.STOP, None),
])
def test_incomplete_replies_are_marked(finish, note):
    _, saved, _ = run([response(part_text("Half"), finish=finish)])

    assert saved == "Half" if note is None else (saved.startswith("Half") and note in saved)


def test_incomplete_reply_after_a_tool_is_marked(user):
    _, saved, _ = run(
        [response(part_call("list_tasks"))],
        [response(part_text("Half"), finish=types.FinishReason.MAX_TOKENS)],
        user_id=user,
    )

    assert "cut off" in saved


def test_model_is_told_the_current_time(user):
    control = TurnControl(time_context="It is Friday in Asia/Kathmandu.")
    _, _, models = run([response(part_call("list_tasks"))], [response(part_text("ok"))],
                       user_id=user, control=control)

    assert all("Asia/Kathmandu" in config.system_instruction for config in models.configs)


def test_time_context_uses_the_users_timezone(user):
    db.set_user_timezone(user, "Asia/Kathmandu")
    from backend.orchestrator.turns import time_context

    def _time_context(user_id):
        return time_context(db.get_user_timezone(user_id))

    assert "Asia/Kathmandu" in _time_context(user)


# ---- configuration ----------------------------------------------------- #
def test_server_time_limit_covers_the_whole_turn():
    assert build_http_options().headers == {"X-Server-Timeout": "180"}


def test_database_path_from_env_file_is_applied(monkeypatch):
    from backend.chat.main import apply_env_settings

    monkeypatch.setattr(db, "DB_PATH", "app.db")
    monkeypatch.setattr("backend.chat.main.load_dotenv",
                        lambda *a, **k: monkeypatch.setenv("DB_PATH", "/tmp/from-env.db"))

    apply_env_settings()

    assert db.DB_PATH == "/tmp/from-env.db"


def test_web_app_reads_env_file_before_its_settings():
    code = (
        "import os, dotenv\n"
        "dotenv.load_dotenv = lambda *a, **k: os.environ.update("
        "ALLOWED_ORIGINS='https://from-env.example', COOKIE_SECURE='true')\n"
        "import backend.orchestrator.main\n"
        "from backend.orchestrator import auth\n"
        "print(sorted(auth.ALLOWED_ORIGINS), auth.COOKIE_SECURE)\n"
    )
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[2],
    ).stdout

    assert output.strip() == "['https://from-env.example'] True"


def test_expired_confirmations_are_purged(user):
    conversation = db.create_conversation(user)["id"]
    db.create_pending_confirmation(user, conversation, "clear_notes", "t", ttl_seconds=-1)

    db.purge_expired()

    conn = db.get_connection()
    assert conn.execute("SELECT count(*) FROM pending_confirmations").fetchone()[0] == 0
    conn.close()


@pytest.mark.parametrize("name", ["Asia/Katmandu", "Asia/Calcutta"])
def test_older_timezone_names_reported_by_browsers_are_accepted(user, name):
    assert db.set_user_timezone(user, name) is True
    assert db.get_user_timezone(user) == name


def test_deleting_a_missing_item_names_nothing(user):
    chat, control = chat_turn(user)
    control.seen_ids["note_id"] = {999}
    result = dispatch(user, "delete_note", {"note_id": 999}, control=control, idempotency_key="x")
    assert result == {"error": "Note not found.", "note_id": 999}


def test_another_users_item_is_not_named(user):
    other = make_user("someone_else", "a-long-password-1")
    note = dispatch(other, "save_note", {"title": "Secret", "content": "x"},
                    idempotency_key="s")
    chat, control = chat_turn(user)
    control.seen_ids["note_id"] = {note["note_id"]}
    result = dispatch(user, "delete_note", {"note_id": note["note_id"]}, control=control,
                      idempotency_key="d")
    assert "error" in result and "Secret" not in json.dumps(result)


def _tasks(user, *titles):
    return [dispatch(user, "create_task", {"title": t}, idempotency_key=f"t-{t}")["task_id"]
            for t in titles]


def test_a_guessed_task_id_is_refused_until_the_tasks_are_listed(user):
    # Seen live: after "remove no 5" the model called delete_task(task_id=5).
    ids = _tasks(user, "One", "Two", "Three", "Four", "Five")
    chat, control = chat_turn(user)

    refused = dispatch(user, "delete_task", {"task_id": 5}, control=control,
                       idempotency_key="guess")
    assert "list_tasks" in refused["error"] and "position" in refused["error"]
    assert clear_cards.list_cards(user, chat) == []  # no card for a guess

    dispatch(user, "list_tasks", {}, control=control)
    card = dispatch(user, "delete_task", {"task_id": ids[4]}, control=control,
                    idempotency_key="real")
    assert card["status"] == "🗑️ Delete card ready" and card["title"] == "Five"


@pytest.mark.parametrize("tool,field,listing", [
    ("delete_note", "note_id", "list_notes"),
    ("update_memory", "memory_id", "list_memories"),
    ("complete_task", "task_id", "list_tasks"),
])
def test_every_change_by_id_needs_an_id_seen_this_turn(user, tool, field, listing):
    args = {field: 1}
    if tool == "update_memory":
        args |= {"title": "t", "content": "c"}
    refused = dispatch(user, tool, args, control=TurnControl(), idempotency_key="k")
    assert listing in refused["error"]


def test_an_id_from_a_create_or_search_in_the_same_turn_is_accepted(user):
    control = TurnControl()
    note = dispatch(user, "save_note", {"title": "Pet", "content": "Dog"}, control=control,
                    idempotency_key="s")
    edited = dispatch(user, "update_note", {"note_id": note["note_id"], "title": "Pet",
                                            "content": "Dog Miso"},
                      control=control, idempotency_key="u")
    assert "error" not in edited

    _, other = chat_turn(user)
    dispatch(user, "search_notes", {"keyword": "Miso"}, control=other)
    card = dispatch(user, "delete_note", {"note_id": note["note_id"]}, control=other,
                    idempotency_key="d")
    assert card["status"] == "🗑️ Delete card ready"


def test_ids_seen_in_one_turn_do_not_carry_into_the_next(user):
    [task] = _tasks(user, "Only")
    first = TurnControl()
    dispatch(user, "list_tasks", {}, control=first)
    refused = dispatch(user, "delete_task", {"task_id": task}, control=TurnControl(),
                       idempotency_key="k")
    assert "error" in refused


@pytest.mark.parametrize("delete", ["one", "all"])
def test_a_task_edited_from_the_sidebar_leaves_no_copy_once_deleted(user, delete):
    task_id = records_data.create_task(user, "Plain")
    records_data.edit_task(user, task_id, "SECRET", None)
    if delete == "one":
        assert records_data.delete_task(user, task_id)
    else:
        records_data._tasks().clear(user, "clear-1")

    stored = [row["response_json"] for row in records_data.stored_answers()]
    assert "SECRET" not in json.dumps(stored)


def _result(user_id, name, arguments, **kwargs):
    return gemini_chat.dispatch_tool_call(
        name, arguments, user_id, user_message="go", history=[],
        confirmation_token="token", **kwargs,
    )


def test_note_and_memory_updates_carry_what_they_replaced(user):
    note = dispatch(user, "save_note", {"title": "Pet", "content": "Dog"}, idempotency_key="n")
    memory = dispatch(user, "save_memory", {"title": "Style", "content": "Long"},
                      idempotency_key="m")

    edited = _result(user, "update_note", {"note_id": note["note_id"], "title": "Pets",
                                           "content": "Dog and cat"}, idempotency_key="u1")
    assert edited.response == {"note_id": note["note_id"], "title": "Pets",
                               "status": "📝 Note updated",
                               "changes": ['Note "Pets": title "Pet" → "Pets"; text changed']}
    assert edited.undo == {"before": {"title": "Pet", "content": "Dog"},
                           "after": {"title": "Pets", "content": "Dog and cat"}}
    # A retry with the same key answers what the first call replaced.
    again = _result(user, "update_note", {"note_id": note["note_id"], "title": "Pets",
                                          "content": "Dog and cat"}, idempotency_key="u1")
    assert again.undo == edited.undo

    remembered = _result(user, "update_memory", {"memory_id": memory["memory_id"],
                                                 "title": "Style", "content": "Short"},
                         idempotency_key="u2")
    assert remembered.undo["before"] == {"title": "Style", "content": "Long"}


def test_an_update_that_changes_nothing_offers_no_undo(user):
    note = dispatch(user, "save_note", {"title": "Pet", "content": "Dog"}, idempotency_key="n")
    same = _result(user, "update_note", {"note_id": note["note_id"], "title": "Pet",
                                         "content": "Dog"}, idempotency_key="u")
    assert same.undo is None


def test_a_deadline_change_carries_the_old_deadline(user):
    db.set_user_timezone(user, "Asia/Kathmandu")
    task = dispatch(user, "create_task", {"title": "Call mum", "due_at_local": "2099-12-01T17:00"},
                    idempotency_key="t")
    moved = _result(user, "update_task", {"task_id": task["task_id"],
                                          "due_at_local": "2099-12-02T09:00"},
                    idempotency_key="u")
    assert moved.response["status"] == "📅 Task deadline updated"
    assert "undo" not in moved.response
    assert moved.undo == {
        "before": {"title": "Call mum", "due_at_utc": "2099-12-01T11:15:00Z",
                   "legacy_due_date": "", "timezone": "Asia/Kathmandu"},
        "after": {"title": "Call mum", "due_at_utc": "2099-12-02T03:15:00Z",
                  "legacy_due_date": "", "timezone": "Asia/Kathmandu"},
    }
    # Undo writes the old deadline back exactly, in any timezone.
    db.set_user_timezone(user, "America/New_York")
    restored = records_data.edit_task(user, task["task_id"], "Call mum",
                                      moved.undo["before"]["due_at_utc"], "America/New_York")
    assert records_data.get_tasks(user)[0]["due_at_utc"] == "2099-12-01T11:15:00Z"


def test_deleting_an_updated_note_forgets_its_old_text_too(user):
    note = dispatch(user, "save_note", {"title": "Pet", "content": "SECRET old"},
                    idempotency_key="n")
    _result(user, "update_note", {"note_id": note["note_id"], "title": "Pet",
                                  "content": "new"}, idempotency_key="u")
    records_data.delete_note(user, note["note_id"])

    stored = [row["response_json"] for row in records_data.stored_answers()]
    assert "SECRET" not in json.dumps(stored)


def test_marking_a_task_done_shows_its_title_to_the_browser_for_an_undo(user):
    chat, control = chat_turn(user)
    task = dispatch(user, "create_task", {"title": "Pay rent"}, control=control,
                    idempotency_key="make")["task_id"]
    done = _result(user, "complete_task", {"task_id": task}, control=control,
                   idempotency_key="done")
    assert done.response == {"task_id": task, "success": True, "status": "✅ Task completed",
                             "changes": ['Task "Pay rent" marked done']}
    assert done.browser == {"title": "Pay rent"}

    # Already done before this call: nothing for an Undo to reopen.
    again = _result(user, "complete_task", {"task_id": task}, control=control,
                    idempotency_key="done-again")
    assert again.response["success"] is True and again.browser is None


# ---- renaming a task (it used to add a second task and offer to delete the first) ---- #
def _gym(user, due="2099-12-01T17:00"):
    return dispatch(user, "create_task", {"title": "Gym", "due_at_local": due},
                    idempotency_key="gym")


def test_rename_keeps_the_deadline_even_with_a_blank_one(user):
    # Gemini may fill the deadline with "" beside a title: that must not clear it.
    gym = _gym(user)
    for number, extra in enumerate(({}, {"due_at_local": ""})):
        name = f"Swimming {number}"
        renamed = _result(user, "update_task", {"task_id": gym["task_id"], "title": name, **extra},
                          idempotency_key=f"u{number}")
        assert renamed.response["status"] == "📅 Task updated"
        assert renamed.response["due_at_utc"] == gym["due_at_utc"]
        [task] = records_data.get_tasks(user)
        assert (task["title"], task["due_at_utc"]) == (name, gym["due_at_utc"])
    assert renamed.undo["before"]["title"] == "Swimming 0"
    assert renamed.undo["after"]["title"] == "Swimming 1"


def test_rename_and_move_is_one_change(user):
    gym = _gym(user)
    both = _result(user, "update_task", {"task_id": gym["task_id"], "title": "Swimming",
                                         "due_at_local": "2099-12-02T09:00"}, idempotency_key="u")
    assert both.response["status"] == "📅 Task updated"
    assert both.undo["before"]["title"] == "Gym"
    assert both.undo["before"]["due_at_utc"] != both.undo["after"]["due_at_utc"]


def test_a_blank_deadline_alone_still_clears(user):
    gym = _gym(user)
    cleared = _result(user, "update_task", {"task_id": gym["task_id"], "due_at_local": ""},
                      idempotency_key="u")
    assert cleared.response["status"] == "📅 Task deadline updated"
    assert records_data.get_tasks(user)[0]["due_at_utc"] == ""


def test_a_blank_title_beside_a_deadline_keeps_the_title(user):
    gym = _gym(user)
    moved = dispatch(user, "update_task", {"task_id": gym["task_id"], "title": "",
                                           "due_at_local": "2099-12-02T09:00"}, idempotency_key="u")
    assert moved["title"] == "Gym" and moved["status"] == "📅 Task deadline updated"


def test_an_update_that_changes_nothing_says_so(user):
    gym = _gym(user)
    same = _result(user, "update_task", {"task_id": gym["task_id"], "title": "Gym"},
                   idempotency_key="u")
    assert same.undo is None and "status" not in same.response
    assert same.response["message"].startswith(
        "The task already had these values, so nothing changed.")


def test_renaming_a_past_task_does_not_warn_about_its_deadline(user):
    gym = _gym(user, "2020-01-01T09:00")
    renamed = dispatch(user, "update_task", {"task_id": gym["task_id"], "title": "Swimming"},
                       idempotency_key="u")
    assert renamed["status"] == "📅 Task updated" and "warning" not in renamed


def test_a_title_that_is_too_long_is_returned_to_the_model(user):
    gym = _gym(user)
    refused = dispatch(user, "update_task", {"task_id": gym["task_id"], "title": "x" * 201},
                       idempotency_key="u")
    assert "200" in refused["error"]
    assert records_data.get_tasks(user)[0]["title"] == "Gym"
