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
