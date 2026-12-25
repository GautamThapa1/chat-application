"""What code already checks about a turn becomes its scores (spans.score)."""

import pytest

from backend.chat.test_chat_stream import (  # noqa: F401  (fixture)
    _chunk, _GeminiClient, _tool_call_chunk, chat_setup,
)
from backend.chat.test_spans_in_turns import record


def test_a_plain_answer_has_only_the_two_scores_every_turn_has(chat_setup):
    rec, _ = record(chat_setup, _GeminiClient([_chunk("Hello.")]))
    assert rec.scores == {"reply_not_empty": True, "tool_errors": 0}


def test_an_answer_the_model_did_not_give_is_scored_empty(chat_setup):
    rec, events = record(chat_setup, _GeminiClient([]))
    assert events[-1].WhichOneof("payload") == "completed"
    assert rec.scores["reply_not_empty"] is False


def test_an_empty_answer_of_a_specialist_is_scored_empty(chat_setup):
    rec, _ = record(chat_setup, _GeminiClient([], calls=[
        [_tool_call_chunk("list_notes")], [], []]))
    assert rec.scores["reply_not_empty"] is False


def test_tool_errors_are_counted(chat_setup):
    rec, _ = record(chat_setup, _GeminiClient([], calls=[
        [_tool_call_chunk("update_note", note_id=999, title="x", content="y")],
        [_tool_call_chunk("list_notes")],
        [_chunk("That note is gone.")]]))
    assert rec.scores == {"reply_not_empty": True, "tool_errors": 1}


def test_a_failed_turn_has_no_reply_score(chat_setup):
    rec, _ = record(chat_setup, _GeminiClient([_chunk("par")], failure=RuntimeError("boom")))
    assert rec.scores == {"tool_errors": 0}
