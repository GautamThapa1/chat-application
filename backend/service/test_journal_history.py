"""Journal drafts follow the chat history they came from."""

import pytest

from backend.service import db, journal, trackers
from backend.service.gemini_chat import dispatch_tool_call
from backend.service.test_chat_stream import (  # noqa: F401 - fixture
    _chunk, _Context, _GeminiClient, _request, _tool_call_chunk, chat_setup,
)
from backend.service.turn_control import TurnControl

ENTRY = {"title": "Run", "content": "Ran 5km.", "category": "personal"}


def propose(user_id, chat, anchor, **extra):
    control = TurnControl(conversation_id=chat, turn_anchor=anchor, **extra)
    result = dispatch_tool_call(
        "propose_journal_entry", ENTRY, user_id, user_message="m", history=[],
        confirmation_token="t", control=control).response
    return result, control


def two_turns(user_id, chat):
    db.save_conversation(user_id, chat, "one", "first", "s1")
    db.save_conversation(user_id, chat, "two", "second", "s2")
    return [m["id"] for m in db.get_conversation_messages(user_id, chat)]


def ids(user_id, chat):
    return [d["draft_id"] for d in journal.list_drafts(user_id, chat)]


def draft_at(user_id, chat, anchor, title):
    return journal.create_draft(
        user_id, chat, "create", {**ENTRY, "title": title, "event_date": "2026-01-01"},
        anchor=anchor)["draft_id"]


def test_editing_a_message_drops_its_drafts_and_later_ones(chat_setup):
    user_id, _, chat, _ = chat_setup
    m = two_turns(user_id, chat)
    first = draft_at(user_id, chat, 0, "first turn")
    draft_at(user_id, chat, m[1], "second turn")
    made_by_edit = draft_at(user_id, chat, m[1], "from the edit")
    assert db.replace_edited_turn(
        user_id, chat, m[2], "new", "reply", "e1", keep_drafts=[made_by_edit])
    assert ids(user_id, chat) == [first, made_by_edit]


def test_regenerating_an_earlier_reply_drops_only_later_drafts(chat_setup):
    user_id, _, chat, _ = chat_setup
    m = two_turns(user_id, chat)
    first = draft_at(user_id, chat, 0, "first turn")
    draft_at(user_id, chat, m[1], "second turn")
    assert db.replace_assistant_response(user_id, chat, m[1], "again", "r1")
    assert ids(user_id, chat) == [first]


def test_a_proposal_during_an_edit_leaves_the_old_draft_alone(chat_setup):
    user_id, _, chat, _ = chat_setup
    old, _ = propose(user_id, chat, 0)
    new, control = propose(user_id, chat, 0, editing=True)
    assert new["draft_id"] != old["draft_id"]
    again, _ = new, control
    assert ids(user_id, chat) == [old["draft_id"], again["draft_id"]]


@pytest.mark.parametrize("calls, left", [
    ([[_chunk("No draft now.")]], 0),
    ([[_tool_call_chunk("transfer_to_journal", instruction="x")],
      [_tool_call_chunk("propose_journal_entry", **ENTRY)], [_chunk("Ready.")]], 1),
])
def test_a_finished_edit_replaces_the_old_card(chat_setup, calls, left):
    user_id, token, chat, handler_for = chat_setup
    db.save_conversation(user_id, chat, "I ran", "ok", "s1")
    prompt = db.get_conversation_messages(user_id, chat)[0]["id"]
    old, _ = propose(user_id, chat, 0)
    events = list(handler_for(_GeminiClient([], calls=calls)).unary_stream(
        _request(chat, message="I ran 5km", request_id="edit", mode="edit",
                 message_id=prompt), _Context(token)))
    assert events[-1].WhichOneof("payload") == "completed"
    assert len(ids(user_id, chat)) == left and old["draft_id"] not in ids(user_id, chat)


def test_an_older_drafts_table_gets_the_new_column(chat_setup):
    conn = db.get_connection()
    with conn:
        conn.execute("ALTER TABLE journal_drafts DROP COLUMN anchor")
    conn.close()
    db.init_db()
    user_id, _, chat, _ = chat_setup
    assert draft_at(user_id, chat, 0, "after upgrade")


TRACKER_CALLS = [
    [_tool_call_chunk("transfer_to_trackers", instruction="Log a 20 min run")],
    [_tool_call_chunk("propose_tracker_record", category="workout",
                      amounts=[{"amount": 20, "unit": "min"}], note="run")],
    [_chunk("Your run is ready to save on the card.")],
]
JOURNAL_CALLS = [
    [_tool_call_chunk("transfer_to_journal", instruction="x")],
    [_tool_call_chunk("propose_journal_entry", **ENTRY)], [_chunk("Ready.")],
]


@pytest.mark.parametrize("calls, listed", [
    (TRACKER_CALLS, lambda user_id, chat: trackers.list_drafts(user_id, chat)),
    (JOURNAL_CALLS, lambda user_id, chat: journal.list_drafts(user_id, chat)),
])
def test_a_regenerated_reply_keeps_the_card_it_made(chat_setup, calls, listed):
    # Seen live: "i ran for 20 min", Dismiss, then Regenerate showed no card.
    # The regenerated turn was anchored on the reply it replaced, so saving it
    # dropped its own new draft.
    user_id, token, chat, handler_for = chat_setup
    db.save_conversation(user_id, chat, "i ran for 20 min", "Your run is ready.", "s1")
    reply = db.get_conversation_messages(user_id, chat)[1]["id"]
    events = list(handler_for(_GeminiClient([], calls=calls)).unary_stream(
        _request(chat, message="ignored", request_id="regen", mode="regenerate",
                 assistant_message_id=reply), _Context(token)))
    assert events[-1].WhichOneof("payload") == "completed"
    assert len(listed(user_id, chat)) == 1


def test_a_regenerated_turn_is_anchored_before_its_prompt(chat_setup):
    user_id, _, chat, _ = chat_setup
    m = two_turns(user_id, chat)  # one, first, two, second
    assert db.turn_anchor(user_id, chat, regenerating=m[3]) == m[1]
    assert db.turn_anchor(user_id, chat, regenerating=m[1]) == 0


# --- a new message clears the cards of earlier turns

def run_turn(handler_for, token, chat, message, calls, request_id):
    return list(handler_for(_GeminiClient([], calls=calls)).unary_stream(
        _request(chat, message=message, request_id=request_id), _Context(token)))


def drafts_left(user_id, chat):
    return ([d["title"] for d in journal.list_drafts(user_id, chat)],
            [[(a["unit"], a["amount_x100"] // 100) for a in d["amounts"]]
             for d in trackers.list_drafts(user_id, chat)])


def test_a_new_message_clears_the_cards_of_earlier_turns(chat_setup):
    user_id, token, chat, handler_for = chat_setup
    run_turn(handler_for, token, chat, "i ran for 20 min", TRACKER_CALLS, "r1")
    run_turn(handler_for, token, chat, "I ran 5km this morning", JOURNAL_CALLS, "r2")
    assert drafts_left(user_id, chat) == (["Run"], [])  # the run card went with turn 2

    run_turn(handler_for, token, chat, "thanks!", [[_chunk("You're welcome.")]], "r3")
    assert drafts_left(user_id, chat) == ([], [])


def test_a_correction_keeps_the_card_it_corrects(chat_setup):
    user_id, token, chat, handler_for = chat_setup
    run_turn(handler_for, token, chat, "i ran for 20 min", TRACKER_CALLS, "r1")
    run_turn(handler_for, token, chat, "sorry, it was 25 min", [
        [_tool_call_chunk("transfer_to_trackers", instruction="It was 25 min")],
        [_tool_call_chunk("correct_tracker_record", amounts=[{"amount": 25, "unit": "min"}])],
        [_chunk("Updated to 25 min.")],
    ], "r2")
    assert drafts_left(user_id, chat) == ([], [[("min", 25)]])


def test_a_failed_reply_leaves_the_cards_alone(chat_setup):
    user_id, token, chat, handler_for = chat_setup
    run_turn(handler_for, token, chat, "i ran for 20 min", TRACKER_CALLS, "r1")
    events = run_turn(handler_for, token, chat, "hello", [], "r2")  # no answer: fails
    assert events[-1].WhichOneof("payload") == "error"
    assert drafts_left(user_id, chat) == ([], [[("min", 20)]])
