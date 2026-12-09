"""Delete-all asks with a card: nothing is deleted until the user presses Delete all."""

import grpc
import pytest

from backend.generated import chat_pb2
from backend.service import clear_cards, db, gemini_chat, trackers
from backend.service.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.service.turn_control import TurnControl
from tests.service import test_supervisor as sup

LUNCH = {"category": "food", "event_date": "2026-12-06", "note": "lunch",
         "amounts": [{"unit": "money", "amount_x100": 45000}]}
WALK = {"category": "workout", "event_date": "2026-12-07", "note": "walk",
        "amounts": [{"unit": "min", "amount_x100": 2000}]}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "clear.db"))
    monkeypatch.setenv("DATABASE_KEY", "clear-card-key")
    monkeypatch.setenv("AGENT_CHECKPOINTS", "0")
    db.init_db()
    return db.register_user("clear_user", "correct-horse")


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "clear")["id"]


def ask(user, chat, name, args=None, **control):
    control = TurnControl(conversation_id=chat, can_confirm=True, **control)
    result = gemini_chat.dispatch_tool_call(
        name, args or {}, user, user_message="delete everything", history=[],
        confirmation_token="unused", control=control).response
    return result, control


def tasks(user, *titles):
    for title in titles:
        db.create_task(user, title)


def record(user, chat, fields):
    draft = trackers.create_draft(user, chat, "create", fields)
    trackers.confirm_draft(user, draft["draft_id"])


def test_asking_shows_a_card_and_deletes_nothing(user, chat):
    tasks(user, "Pay rent", "Gym")
    result, control = ask(user, chat, "clear_tasks")
    assert result["status"] == "🗑️ Delete-all card ready" and "card" in result["message"]
    assert "confirm clear" not in str(result)
    assert control.clear_cards == ["clear_tasks"]
    assert clear_cards.list_cards(user, chat) == [
        {"action": "clear_tasks", "scope": "", "count": 2}]
    assert len(db.get_tasks(user)) == 2


def test_pressing_delete_all_deletes_once(user, chat):
    tasks(user, "Pay rent", "Gym")
    ask(user, chat, "clear_tasks")
    assert clear_cards.confirm(user, chat, "clear_tasks") == {
        "action": "clear_tasks", "scope": "", "deleted_count": 2}
    assert db.get_tasks(user) == [] and clear_cards.list_cards(user, chat) == []
    with pytest.raises(db.ConfirmationInvalid):
        clear_cards.confirm(user, chat, "clear_tasks")


def test_notes_have_a_card_too(user, chat):
    db.save_note(user, "Wifi", "4471")
    ask(user, chat, "clear_notes")
    assert clear_cards.list_cards(user, chat)[0]["count"] == 1
    assert clear_cards.confirm(user, chat, "clear_notes")["deleted_count"] == 1
    assert db.search_notes(user, "") == []


def test_a_tracker_category_card_deletes_only_that_category(user, chat):
    record(user, chat, LUNCH), record(user, chat, WALK)
    ask(user, chat, "clear_tracker_records", {"category": "food"})
    assert clear_cards.list_cards(user, chat) == [
        {"action": "clear_trackers", "scope": "food", "count": 1}]
    assert clear_cards.confirm(user, chat, "clear_trackers")["deleted_count"] == 1
    assert [r["category"] for r in trackers.list_records(user)] == ["workout"]


def test_keep_dismisses_the_card(user, chat):
    tasks(user, "Gym")
    ask(user, chat, "clear_tasks")
    assert clear_cards.dismiss(user, chat, "clear_tasks") is True
    assert clear_cards.list_cards(user, chat) == [] and len(db.get_tasks(user)) == 1


def test_another_user_cannot_confirm_or_see_the_card(user, chat):
    tasks(user, "Gym")
    ask(user, chat, "clear_tasks")
    other = db.register_user("clear_other", "correct-horse")
    assert clear_cards.list_cards(other, chat) == []
    with pytest.raises(db.ConfirmationInvalid):
        clear_cards.confirm(other, chat, "clear_tasks")
    assert len(db.get_tasks(user)) == 1


def test_an_expired_card_cannot_be_confirmed(user, chat):
    tasks(user, "Gym")
    clear_cards.request(user, chat, "clear_tasks", ttl_seconds=-1)
    assert clear_cards.list_cards(user, chat) == []
    with pytest.raises(db.ConfirmationInvalid):
        clear_cards.confirm(user, chat, "clear_tasks")


def test_a_regenerated_reply_cannot_ask(user, chat):
    result, _ = ask(user, chat, "clear_tasks", allow_writes=False)
    assert result["error"].startswith("Changes are blocked")
    assert clear_cards.list_cards(user, chat) == []


def test_one_reply_can_ask_for_several_and_adds_no_phrase(user, chat):
    models = sup.Models(
        streams=[
            [sup.response(sup.call("transfer_to_notes", instruction="clear"),
                          sup.call("transfer_to_tasks", instruction="clear"))],
            [sup.response(sup.call("clear_notes"))],
            [sup.response(sup.call("clear_tasks"))],
        ],
        replies=[sup.response(sup.text("Notes card ready.")),
                 sup.response(sup.text("Tasks card ready."))],
    )
    reply, _ = sup.turn(user, models, conversation_id=chat)
    assert reply == "Notes card ready.\n\nTasks card ready."
    assert {c["action"] for c in clear_cards.list_cards(user, chat)} == {
        "clear_notes", "clear_tasks"}


def test_a_new_message_drops_earlier_cards(user, chat):
    ask(user, chat, "clear_tasks")
    db.save_conversation(user, chat, "never mind", "OK.", "r1",
                         keep_drafts=[], keep_tracker_drafts=[], keep_clear_cards=[])
    assert clear_cards.list_cards(user, chat) == []
    ask(user, chat, "clear_notes")
    db.save_conversation(user, chat, "clear notes", "Card ready.", "r2",
                         keep_drafts=[], keep_tracker_drafts=[],
                         keep_clear_cards=["clear_notes"])
    assert [c["action"] for c in clear_cards.list_cards(user, chat)] == ["clear_notes"]


def test_rpcs_list_confirm_and_dismiss(grpc_runtime):
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    db.create_task(user_id, "Gym")
    clear_cards.request(user_id, chat, "clear_tasks")
    clear_cards.request(user_id, chat, "clear_notes")

    listed = stub.ListClearCards(
        chat_pb2.ListClearCardsRequest(conversation_id=chat), metadata=metadata)
    assert {(c.action, c.count) for c in listed.cards} == {
        ("clear_tasks", 1), ("clear_notes", 0)}

    done = stub.ConfirmClearCard(chat_pb2.ClearCardRequest(
        conversation_id=chat, action="clear_tasks"), metadata=metadata)
    assert done.deleted_count == 1 and db.get_tasks(user_id) == []
    with pytest.raises(grpc.RpcError) as gone:
        stub.ConfirmClearCard(chat_pb2.ClearCardRequest(
            conversation_id=chat, action="clear_tasks"), metadata=metadata)
    assert gone.value.code() == grpc.StatusCode.NOT_FOUND

    stub.DismissClearCard(chat_pb2.ClearCardRequest(
        conversation_id=chat, action="clear_notes"), metadata=metadata)
    assert stub.ListClearCards(chat_pb2.ListClearCardsRequest(
        conversation_id=chat), metadata=metadata).cards == []
    with pytest.raises(grpc.RpcError) as bad:
        stub.ConfirmClearCard(chat_pb2.ClearCardRequest(
            conversation_id=chat, action="clear_everything"), metadata=metadata)
    assert bad.value.code() == grpc.StatusCode.INVALID_ARGUMENT


# ---------- Memories and journal ----------
from backend.service import journal, memory_store  # noqa: E402

ENTRY = {"title": "River walk", "content": "Cold and bright.", "event_date": "2026-12-05",
         "category": "personal", "tags": ["walk"]}


def entry(user, chat, **fields):
    draft = journal.create_draft(user, chat, "create", {**ENTRY, **fields})
    return journal.confirm_draft(user, draft["draft_id"])


def test_memories_have_a_card_and_go_with_their_vectors(user, chat):
    other = db.register_user("someone_else", "correct-horse")
    memory_store.save_memory(user, "Diet", "Vegetarian")
    memory_store.save_memory(user, "Style", "Short answers")
    kept = memory_store.save_memory(other, "Theirs", "kept")
    result, control = ask(user, chat, "clear_memories")
    assert result["status"] == "🗑️ Delete-all card ready" and "memories" in result["message"]
    assert control.clear_cards == ["clear_memories"]
    assert clear_cards.list_cards(user, chat) == [
        {"action": "clear_memories", "scope": "", "count": 2}]
    assert memory_store.list_memories(user)[1] == 2, "nothing deleted before the press"

    assert clear_cards.confirm(user, chat, "clear_memories")["deleted_count"] == 2
    assert memory_store.list_memories(user)[0] == []
    assert [m["id"] for m in memory_store.list_memories(other)[0]] == [kept]
    conn = db.get_connection()
    left = conn.execute("""SELECT COUNT(*) FROM item_vectors v JOIN items i ON i.id = v.item_id
                            WHERE i.user_id = ?""", (user,)).fetchone()[0]
    conn.close()
    assert left == 0


def test_the_journal_has_a_card_and_takes_its_drafts_with_it(user, chat):
    first = entry(user, chat)
    entry(user, chat, title="Planning day", event_date="2026-12-04")
    journal.create_draft(user, chat, "edit", {**ENTRY, "title": "Edited"}, entry_id=first["entry_id"])
    journal.create_draft(user, chat, "create", {**ENTRY, "title": "Still pending"})
    result, control = ask(user, chat, "clear_journal")
    assert "journal entries" in result["message"]
    assert clear_cards.list_cards(user, chat) == [
        {"action": "clear_journal", "scope": "", "count": 2}]

    assert clear_cards.confirm(user, chat, "clear_journal")["deleted_count"] == 2
    assert journal.list_entries(user)[0] == []
    assert journal.list_drafts(user, chat) == [], "drafts hold copies of the text"
    with pytest.raises(db.ConfirmationInvalid):
        clear_cards.confirm(user, chat, "clear_journal")


def test_an_older_confirmations_table_is_rebuilt_for_the_new_cards(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "old.db"))
    monkeypatch.setenv("DATABASE_KEY", "clear-card-key")
    db.init_db()
    user_id = db.register_user("old_user", "correct-horse")
    chat_id = db.create_conversation(user_id, "old")["id"]
    clear_cards.request(user_id, chat_id, "clear_trackers", "food")
    conn = db.get_connection()
    with conn:  # the table as it was before memories and journal had cards
        conn.execute("ALTER TABLE pending_confirmations RENAME TO newer")
        conn.execute("""CREATE TABLE pending_confirmations (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            conversation_id INTEGER NOT NULL,
            action TEXT NOT NULL CHECK (action IN ('clear_notes', 'clear_tasks', 'clear_trackers')),
            token_hash TEXT NOT NULL, expires_at INTEGER NOT NULL,
            scope TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (user_id, conversation_id, action),
            FOREIGN KEY (conversation_id, user_id)
                REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE)""")
        conn.execute("INSERT INTO pending_confirmations SELECT * FROM newer")
        conn.execute("DROP TABLE newer")
    conn.close()

    db.init_db()

    assert clear_cards.list_cards(user_id, chat_id) == [
        {"action": "clear_trackers", "scope": "food", "count": 0}], "rows and scope kept"
    clear_cards.request(user_id, chat_id, "clear_journal")
    clear_cards.request(user_id, chat_id, "clear_memories")
    assert {c["action"] for c in clear_cards.list_cards(user_id, chat_id)} == {
        "clear_trackers", "clear_journal", "clear_memories"}


def test_a_regenerated_reply_cannot_ask_to_clear_memories_or_the_journal(user, chat):
    memory_store.save_memory(user, "Diet", "Vegetarian")
    for name in ("clear_memories", "clear_journal"):
        result, _ = ask(user, chat, name, allow_writes=False)
        assert result["error"].startswith("Changes are blocked"), name
    assert clear_cards.list_cards(user, chat) == []


def test_the_memory_and_journal_agents_know_their_delete_all():
    from backend.service.gemini.agent.supervisor import AGENTS, agent_prompt

    assert "clear_memories" in AGENTS["search"][1] and "clear_memories" in agent_prompt("search")
    assert "clear_journal" in AGENTS["journal"][1] and "clear_journal" in agent_prompt("journal")
    for name in ("search", "journal"):
        assert "never ask them to type anything" in " ".join(agent_prompt(name).split())


# ---------- Deleting one note, task or memory waits for the user too ----------

def turn(chat, **extra):
    return TurnControl(conversation_id=chat, can_confirm=True, **extra)


def call(user, control, name, args):
    return gemini_chat.dispatch_tool_call(
        name, args, user, user_message="delete it", history=[],
        confirmation_token="unused", idempotency_key="k", control=control).response


def test_deleting_a_note_asks_with_a_card_and_deletes_on_the_press(user, chat):
    note = db.save_note(user, "Packing list", "passport")
    control = turn(chat)
    call(user, control, "list_notes", {})
    result = call(user, control, "delete_note", {"note_id": note})
    assert result["status"] == "🗑️ Delete card ready" and "Packing list" in result["message"]
    assert len(db.search_notes(user, "")) == 1, "nothing deleted yet"
    assert control.clear_cards == [f"delete_note:{note}"]
    assert clear_cards.list_cards(user, chat) == [
        {"action": "delete_note", "scope": str(note), "count": 1, "title": "Packing list"}]

    done = clear_cards.confirm(user, chat, "delete_note", str(note))
    assert done == {"action": "delete_note", "scope": str(note), "deleted_count": 1}
    assert db.search_notes(user, "") == []
    with pytest.raises(db.ConfirmationInvalid):
        clear_cards.confirm(user, chat, "delete_note", str(note))


def test_two_deletes_in_one_reply_make_two_cards(user, chat):
    first, second = db.save_note(user, "A", "a"), db.save_note(user, "B", "b")
    control = turn(chat)
    call(user, control, "list_notes", {})
    call(user, control, "delete_note", {"note_id": first})
    call(user, control, "delete_note", {"note_id": second})
    assert [c["title"] for c in clear_cards.list_cards(user, chat)] == ["A", "B"]
    clear_cards.confirm(user, chat, "delete_note", str(first))
    assert [n["title"] for n in db.search_notes(user, "")] == ["B"]
    assert clear_cards.dismiss(user, chat, "delete_note", str(second))
    assert [n["title"] for n in db.search_notes(user, "")] == ["B"], "Keep deletes nothing"
    assert clear_cards.list_cards(user, chat) == []


def test_task_and_memory_deletes_wait_for_the_press(user, chat):
    task = db.create_task(user, "Call mum", due_at_local="2099-01-01T09:00")
    memory = memory_store.save_memory(user, "Diet", "Vegetarian")
    control = turn(chat)
    call(user, control, "list_tasks", {})
    call(user, control, "list_memories", {})
    call(user, control, "delete_task", {"task_id": task})
    call(user, control, "delete_memory", {"memory_id": memory})
    assert len(db.get_tasks(user)) == 1 and memory_store.list_memories(user)[1] == 1
    assert {(c["action"], c["title"]) for c in clear_cards.list_cards(user, chat)} == {
        ("delete_task", "Call mum"), ("delete_memory", "Diet")}

    clear_cards.confirm(user, chat, "delete_task", str(task))
    clear_cards.confirm(user, chat, "delete_memory", str(memory))
    assert db.get_tasks(user) == [] and memory_store.list_memories(user)[1] == 0
    conn = db.get_connection()
    assert conn.execute("SELECT COUNT(*) FROM task_reminders WHERE task_id = ?",
                        (task,)).fetchone()[0] == 0
    conn.close()


def test_a_delete_card_cannot_be_widened_or_used_by_someone_else(user, chat):
    mine, other_note = db.save_note(user, "Mine", "x"), db.save_note(user, "Other", "y")
    control = turn(chat)
    call(user, control, "list_notes", {})
    call(user, control, "delete_note", {"note_id": mine})
    with pytest.raises(db.ConfirmationInvalid):
        clear_cards.confirm(user, chat, "delete_note", str(other_note))
    stranger = db.register_user("stranger", "correct-horse")
    with pytest.raises(db.ConfirmationInvalid):
        clear_cards.confirm(stranger, chat, "delete_note", str(mine))
    assert len(db.search_notes(user, "")) == 2


def test_a_missing_item_gets_no_card_and_a_card_for_a_gone_item_disappears(user, chat):
    note = db.save_note(user, "Gone soon", "x")
    control = turn(chat)
    call(user, control, "list_notes", {})
    call(user, control, "delete_note", {"note_id": note})
    db.delete_note(user, note)  # deleted from the sidebar meanwhile
    assert clear_cards.list_cards(user, chat) == []

    control = turn(chat)
    control.seen_ids["note_id"] = {999}
    result = call(user, control, "delete_note", {"note_id": 999})
    assert "error" in result and clear_cards.list_cards(user, chat) == []


def test_a_new_message_keeps_only_the_delete_cards_it_made(user, chat):
    old, new = db.save_note(user, "Old", "x"), db.save_note(user, "New", "y")
    control = turn(chat)
    call(user, control, "list_notes", {})
    call(user, control, "delete_note", {"note_id": old})
    control = turn(chat)
    call(user, control, "list_notes", {})
    call(user, control, "delete_note", {"note_id": new})
    db.save_conversation(user, chat, "delete New", "Card ready.", "r1", keep_drafts=[],
                         keep_tracker_drafts=[], keep_clear_cards=control.clear_cards)
    assert [c["title"] for c in clear_cards.list_cards(user, chat)] == ["New"]


def test_a_regenerated_reply_cannot_ask_to_delete(user, chat):
    note = db.save_note(user, "Keep", "x")
    control = turn(chat, allow_writes=False)
    call(user, control, "list_notes", {})
    assert call(user, control, "delete_note", {"note_id": note})["error"].startswith("Changes are blocked")
    assert clear_cards.list_cards(user, chat) == []


def test_a_confirmations_table_without_single_deletes_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "older.db"))
    monkeypatch.setenv("DATABASE_KEY", "clear-card-key")
    db.init_db()
    user_id = db.register_user("older", "correct-horse")
    chat_id = db.create_conversation(user_id, "older")["id"]
    clear_cards.request(user_id, chat_id, "clear_journal")
    conn = db.get_connection()
    with conn:  # before single deletes: no delete_* actions, scope not in the key
        conn.execute("ALTER TABLE pending_confirmations RENAME TO newer")
        conn.execute("""CREATE TABLE pending_confirmations (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            conversation_id INTEGER NOT NULL,
            action TEXT NOT NULL CHECK (action IN ('clear_notes', 'clear_tasks', 'clear_trackers',
                                                   'clear_memories', 'clear_journal')),
            token_hash TEXT NOT NULL, expires_at INTEGER NOT NULL,
            scope TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (user_id, conversation_id, action),
            FOREIGN KEY (conversation_id, user_id)
                REFERENCES conversations(conversation_id, user_id) ON DELETE CASCADE)""")
        conn.execute("INSERT INTO pending_confirmations SELECT * FROM newer")
        conn.execute("DROP TABLE newer")
    conn.close()

    db.init_db()

    a, b = db.save_note(user_id, "A", "a"), db.save_note(user_id, "B", "b")
    clear_cards.request(user_id, chat_id, "delete_note", str(a))
    clear_cards.request(user_id, chat_id, "delete_note", str(b))
    assert sorted(c["action"] + c["scope"] for c in clear_cards.list_cards(user_id, chat_id)) == sorted(
        ["clear_journal", f"delete_note{a}", f"delete_note{b}"])


def test_card_messages_say_the_card_is_already_shown_and_give_the_reply(user, chat):
    # Seen live: "This will prepare a confirmation card to delete your note ...".
    note = db.save_note(user, "Old code", "1")
    control = turn(chat)
    call(user, control, "list_notes", {})
    single = call(user, control, "delete_note", {"note_id": note})["message"]
    every = call(user, control, "clear_tasks", {})["message"]
    for message in (single, every):
        assert "already shows" in message and "say so in one short sentence" not in message
        assert "prepare" in message  # named, so the model does not say it
    assert 'Press Delete on the card to delete the note "Old code".' in single
    assert "Press Delete all on the card to delete all tasks." in every


def test_the_users_decisions_are_logged_with_names_and_counts_only(grpc_runtime, caplog):
    import logging
    user_id, _, chat, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    db.create_task(user_id, "Secret errand")
    clear_cards.request(user_id, chat, "clear_tasks")
    clear_cards.request(user_id, chat, "clear_notes")
    with caplog.at_level(logging.INFO, logger="backend.service"):
        stub.ConfirmClearCard(chat_pb2.ClearCardRequest(
            conversation_id=chat, action="clear_tasks"), metadata=metadata)
        stub.DismissClearCard(chat_pb2.ClearCardRequest(
            conversation_id=chat, action="clear_notes"), metadata=metadata)
        stub.Register(chat_pb2.RegisterRequest(username="newperson", password="correct-horse"))
        with pytest.raises(grpc.RpcError):
            stub.Login(chat_pb2.LoginRequest(username="newperson", password="wrong-password"))
    lines = [r.getMessage() for r in caplog.records if r.name.startswith("backend.service.chat_service")]
    assert f"Delete card confirmed action=clear_tasks deleted=1 user_id={user_id}" in lines
    assert f"Delete card kept action=clear_notes user_id={user_id}" in lines
    assert any(line.startswith("User registered user_id=") for line in lines)
    assert "Login refused" in lines
    assert not any("newperson" in line or "Secret errand" in line for line in caplog.text.splitlines())
