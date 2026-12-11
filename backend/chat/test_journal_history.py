"""Journal and tracker cards follow the chat's runs: any new run ends the
pending ones, except those a new message's turn corrects or repeats."""

import pytest

from backend.chat import db
from backend.chat.proposal_testing import pending
from backend.chat.test_chat_stream import (  # noqa: F401 - fixture
    _chunk, _Context, _GeminiClient, _request, _tool_call_chunk, chat_setup,
)

ENTRY = {"title": "Run", "content": "Ran 5km.", "category": "personal"}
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


def run_turn(handler_for, token, chat, message, calls, request_id, **fields):
    return list(handler_for(_GeminiClient([], calls=calls)).unary_stream(
        _request(chat, message=message, request_id=request_id, **fields), _Context(token)))


def cards_left(user_id, chat):
    cards = pending(user_id, chat)
    return ([c["fields"]["title"] for c in cards if c["type"] == "journal"],
            [[(a["unit"], a["amount_x100"] // 100) for a in c["fields"]["amounts"]]
             for c in cards if c["type"] == "tracker"])


@pytest.mark.parametrize("calls, left", [
    ([[_chunk("No draft now.")]], ([], [])),
    (JOURNAL_CALLS, (["Run"], [])),
])
def test_a_finished_edit_replaces_the_old_card(chat_setup, calls, left):
    user_id, token, chat, handler_for = chat_setup
    run_turn(handler_for, token, chat, "I ran", JOURNAL_CALLS, "r1")
    old = pending(user_id, chat)
    prompt = db.get_conversation_messages(user_id, chat)[0]["id"]
    events = run_turn(handler_for, token, chat, "I ran 5km", calls, "edit",
                      mode="edit", message_id=prompt)
    assert events[-1].WhichOneof("payload") == "completed"
    assert cards_left(user_id, chat) == left
    assert old[0]["proposal_id"] not in [c["proposal_id"] for c in pending(user_id, chat)]


@pytest.mark.parametrize("calls, kind", [(TRACKER_CALLS, "tracker"), (JOURNAL_CALLS, "journal")])
def test_a_regenerated_reply_keeps_the_card_it_made(chat_setup, calls, kind):
    # Seen live: "i ran for 20 min", Dismiss, then Regenerate showed no card.
    user_id, token, chat, handler_for = chat_setup
    db.save_conversation(user_id, chat, "i ran for 20 min", "Your run is ready.", "s1")
    reply = db.get_conversation_messages(user_id, chat)[1]["id"]
    events = run_turn(handler_for, token, chat, "ignored", calls, "regen",
                      mode="regenerate", assistant_message_id=reply)
    assert events[-1].WhichOneof("payload") == "completed"
    assert [c["type"] for c in pending(user_id, chat)] == [kind]


def test_a_regenerated_turn_is_anchored_before_its_prompt(chat_setup):
    user_id, _, chat, _ = chat_setup
    db.save_conversation(user_id, chat, "one", "first", "s1")
    db.save_conversation(user_id, chat, "two", "second", "s2")
    m = [m["id"] for m in db.get_conversation_messages(user_id, chat)]
    assert db.turn_anchor(user_id, chat, regenerating=m[3]) == m[1]
    assert db.turn_anchor(user_id, chat, regenerating=m[1]) == 0


def test_a_new_message_clears_the_cards_of_earlier_turns(chat_setup):
    user_id, token, chat, handler_for = chat_setup
    run_turn(handler_for, token, chat, "i ran for 20 min", TRACKER_CALLS, "r1")
    run_turn(handler_for, token, chat, "I ran 5km this morning", JOURNAL_CALLS, "r2")
    assert cards_left(user_id, chat) == (["Run"], [])  # the run card went with turn 2

    run_turn(handler_for, token, chat, "thanks!", [[_chunk("You're welcome.")]], "r3")
    assert cards_left(user_id, chat) == ([], [])


def test_a_correction_keeps_the_card_it_corrects(chat_setup):
    user_id, token, chat, handler_for = chat_setup
    run_turn(handler_for, token, chat, "i ran for 20 min", TRACKER_CALLS, "r1")
    [before] = pending(user_id, chat)
    run_turn(handler_for, token, chat, "sorry, it was 25 min", [
        [_tool_call_chunk("transfer_to_trackers", instruction="It was 25 min")],
        [_tool_call_chunk("correct_tracker_record", amounts=[{"amount": 25, "unit": "min"}])],
        [_chunk("Updated to 25 min.")],
    ], "r2")
    assert cards_left(user_id, chat) == ([], [[("min", 25)]])
    assert pending(user_id, chat)[0]["proposal_id"] == before["proposal_id"]


def test_a_failed_reply_leaves_no_card(chat_setup):
    user_id, token, chat, handler_for = chat_setup
    run_turn(handler_for, token, chat, "i ran for 20 min", TRACKER_CALLS, "r1")
    events = run_turn(handler_for, token, chat, "hello", [], "r2")  # no answer: fails
    assert events[-1].WhichOneof("payload") == "error"
    assert cards_left(user_id, chat) == ([], [])


def test_a_failed_reply_that_proposed_leaves_no_card(chat_setup):
    user_id, token, chat, handler_for = chat_setup
    events = run_turn(handler_for, token, chat, "I ran 5km", JOURNAL_CALLS[:2], "r1")
    assert events[-1].WhichOneof("payload") == "error"
    assert cards_left(user_id, chat) == ([], [])
