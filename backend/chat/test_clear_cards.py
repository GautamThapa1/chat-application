"""Delete-all asks with a card: nothing is deleted until the user presses Delete all."""

from tests import records_data
import grpc
import pytest

from tests.proposal_testing import add_journal_entry, journal_entries, tracker_records, tracker_totals

from backend.chat.grpc_test_support import make_user
from tests.proposal_testing import journal_entry, save, saved_record
from backend.generated import chat_pb2
from backend.chat import clear_cards, db, trackers
from backend.llm import gemini_chat
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.llm.turn_control import TurnControl
from tests.chat import test_supervisor as sup

LUNCH = {"category": "food", "event_date": "2026-12-06", "note": "lunch",
         "amounts": [{"unit": "money", "amount_x100": 45000}]}
WALK = {"category": "workout", "event_date": "2026-12-07", "note": "walk",
        "amounts": [{"unit": "min", "amount_x100": 2000}]}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "clear.db"))
    monkeypatch.setenv("DATABASE_KEY", "clear-card-key")
    db.init_db()
    return make_user("clear_user", "correct-horse")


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
        records_data.create_task(user, title)


def record(user, chat, fields):
    saved_record(user, chat, fields)


def test_asking_shows_a_card_and_deletes_nothing(user, chat):
    tasks(user, "Pay rent", "Gym")
    result, control = ask(user, chat, "clear_tasks")
    assert result["status"] == "🗑️ Delete-all card ready" and "card" in result["message"]
    assert "confirm clear" not in str(result)
    assert control.clear_cards == ["clear_tasks"]
    assert clear_cards.list_cards(user, chat) == [{"action": "clear_tasks", "scope": ""}]
    assert len(records_data.get_tasks(user)) == 2


def test_a_tracker_category_card_deletes_only_that_category(user, chat):
    record(user, chat, LUNCH), record(user, chat, WALK)
    ask(user, chat, "clear_tracker_records", {"category": "food"})
    assert clear_cards.list_cards(user, chat) == [{"action": "clear_trackers", "scope": "food"}]
    assert len(tracker_records(user)) == 2, "nothing deleted before the press"


def test_keep_dismisses_the_card(user, chat):
    tasks(user, "Gym")
    ask(user, chat, "clear_tasks")
    assert clear_cards.dismiss(user, chat, "clear_tasks") is True
    assert clear_cards.list_cards(user, chat) == [] and len(records_data.get_tasks(user)) == 1


def test_another_user_cannot_confirm_or_see_the_card(user, chat):
    tasks(user, "Gym")
    ask(user, chat, "clear_tasks")
    other = make_user("clear_other", "correct-horse")
    assert clear_cards.list_cards(other, chat) == []
    assert clear_cards.dismiss(other, chat, "clear_tasks") is False
    assert len(clear_cards.list_cards(user, chat)) == 1


def test_an_expired_card_cannot_be_confirmed(user, chat):
    tasks(user, "Gym")
    clear_cards.request(user, chat, "clear_tasks", ttl_seconds=-1)
    assert clear_cards.list_cards(user, chat) == []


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
                         keep_clear_cards=[])
    assert clear_cards.list_cards(user, chat) == []
    ask(user, chat, "clear_notes")
    db.save_conversation(user, chat, "clear notes", "Card ready.", "r2",
                         keep_clear_cards=["clear_notes"])
    assert [c["action"] for c in clear_cards.list_cards(user, chat)] == ["clear_notes"]


# ---------- Memories and journal ----------
from backend.chat import journal  # noqa: E402

ENTRY = {"title": "River walk", "content": "Cold and bright.", "event_date": "2026-12-05",
         "category": "personal", "tags": ["walk"]}


def entry(user, chat, **fields):
    return save(user, chat, journal_entry(user, chat, "create", {**ENTRY, **fields}))


def test_an_older_confirmations_table_is_rebuilt_for_the_new_cards(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "old.db"))
    monkeypatch.setenv("DATABASE_KEY", "clear-card-key")
    db.init_db()
    user_id = make_user("old_user", "correct-horse")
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
        {"action": "clear_trackers", "scope": "food"}], "rows and scope kept"
    clear_cards.request(user_id, chat_id, "clear_journal")
    clear_cards.request(user_id, chat_id, "clear_memories")
    assert {c["action"] for c in clear_cards.list_cards(user_id, chat_id)} == {
        "clear_trackers", "clear_journal", "clear_memories"}


def test_a_regenerated_reply_cannot_ask_to_clear_memories_or_the_journal(user, chat):
    records_data.save_memory(user, "Diet", "Vegetarian")
    for name in ("clear_memories", "clear_journal"):
        result, _ = ask(user, chat, name, allow_writes=False)
        assert result["error"].startswith("Changes are blocked"), name
    assert clear_cards.list_cards(user, chat) == []


def test_the_memory_and_journal_agents_know_their_delete_all():
    from backend.llm.graph.supervisor import AGENTS, agent_prompt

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
    note = records_data.save_note(user, "Packing list", "passport")
    control = turn(chat)
    call(user, control, "list_notes", {})
    result = call(user, control, "delete_note", {"note_id": note})
    assert result["status"] == "🗑️ Delete card ready" and "Packing list" in result["message"]
    assert len(records_data.search_notes(user, "")) == 1, "nothing deleted yet"
    assert control.clear_cards == [f"delete_note:{note}"]
    assert clear_cards.list_cards(user, chat) == [{"action": "delete_note", "scope": str(note)}]


def test_two_deletes_in_one_reply_make_two_cards(user, chat):
    first, second = records_data.save_note(user, "A", "a"), records_data.save_note(user, "B", "b")
    control = turn(chat)
    call(user, control, "list_notes", {})
    call(user, control, "delete_note", {"note_id": first})
    call(user, control, "delete_note", {"note_id": second})
    assert [c["scope"] for c in clear_cards.list_cards(user, chat)] == [str(first), str(second)]
    assert clear_cards.dismiss(user, chat, "delete_note", str(second))
    assert len(records_data.search_notes(user, "")) == 2, "Keep deletes nothing"
    assert [c["scope"] for c in clear_cards.list_cards(user, chat)] == [str(first)]


def test_a_missing_item_gets_no_card(user, chat):
    control = turn(chat)
    control.seen_ids["note_id"] = {999}
    result = call(user, control, "delete_note", {"note_id": 999})
    assert "error" in result and clear_cards.list_cards(user, chat) == []


def test_a_new_message_keeps_only_the_delete_cards_it_made(user, chat):
    old, new = records_data.save_note(user, "Old", "x"), records_data.save_note(user, "New", "y")
    control = turn(chat)
    call(user, control, "list_notes", {})
    call(user, control, "delete_note", {"note_id": old})
    control = turn(chat)
    call(user, control, "list_notes", {})
    call(user, control, "delete_note", {"note_id": new})
    db.save_conversation(user, chat, "delete New", "Card ready.", "r1", keep_clear_cards=control.clear_cards)
    assert [c["scope"] for c in clear_cards.list_cards(user, chat)] == [str(new)]


def test_a_regenerated_reply_cannot_ask_to_delete(user, chat):
    note = records_data.save_note(user, "Keep", "x")
    control = turn(chat, allow_writes=False)
    call(user, control, "list_notes", {})
    assert call(user, control, "delete_note", {"note_id": note})["error"].startswith("Changes are blocked")
    assert clear_cards.list_cards(user, chat) == []


def test_a_confirmations_table_without_single_deletes_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "older.db"))
    monkeypatch.setenv("DATABASE_KEY", "clear-card-key")
    db.init_db()
    user_id = make_user("older", "correct-horse")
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

    a, b = records_data.save_note(user_id, "A", "a"), records_data.save_note(user_id, "B", "b")
    clear_cards.request(user_id, chat_id, "delete_note", str(a))
    clear_cards.request(user_id, chat_id, "delete_note", str(b))
    assert sorted(c["action"] + c["scope"] for c in clear_cards.list_cards(user_id, chat_id)) == sorted(
        ["clear_journal", f"delete_note{a}", f"delete_note{b}"])


def test_card_messages_say_the_card_is_already_shown_and_give_the_reply(user, chat):
    # Seen live: "This will prepare a confirmation card to delete your note ...".
    note = records_data.save_note(user, "Old code", "1")
    control = turn(chat)
    call(user, control, "list_notes", {})
    single = call(user, control, "delete_note", {"note_id": note})["message"]
    every = call(user, control, "clear_tasks", {})["message"]
    for message in (single, every):
        assert "already shows" in message and "say so in one short sentence" not in message
        assert "prepare" in message  # named, so the model does not say it
    assert 'Press Delete on the card to delete the note "Old code".' in single
    assert "Press Delete all on the card to delete all tasks." in every


