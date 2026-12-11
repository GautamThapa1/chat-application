"""A model call that brings no text and no tool call is retried once, then
answered with a fixed reply instead of failing the turn."""

import logging
import threading
from types import SimpleNamespace

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db
from backend.llm.graph.nodes import EMPTY_REPLY
from backend.llm.turn_control import TurnStopped
from tests.chat.test_supervisor import Models, call, response, text, turn


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "empty.db"))
    monkeypatch.setenv("DATABASE_KEY", "empty-reply-test-key")
    monkeypatch.setenv("AGENT_CHECKPOINTS", "0")
    db.init_db()
    return make_user("empty_user", "correct-horse")


def empty():
    return response()


def blocked():
    return SimpleNamespace(
        candidates=[], prompt_feedback=SimpleNamespace(block_reason="SAFETY"), text="")


def test_an_empty_specialist_reply_is_tried_again(user):
    models = Models(streams=[
        [response(call("transfer_to_notes", instruction="List my notes"))],
        [empty()],
        [response(text("You have no notes."))],
    ])

    reply, _ = turn(user, models, "list my notes")

    assert reply == "You have no notes."
    assert len(models.stream_configs) == 3


def test_a_specialist_that_stays_empty_gives_the_fixed_reply(user):
    models = Models(streams=[
        [response(call("transfer_to_notes", instruction="List my notes"))],
        [empty()],
        [empty()],
    ])

    reply, _ = turn(user, models, "list my notes")

    assert reply == EMPTY_REPLY


def test_an_empty_router_reply_is_tried_again(user):
    models = Models(streams=[[empty()], [response(text("Hi there!"))]])

    reply, _ = turn(user, models, "hello")

    assert reply == "Hi there!"


def test_a_blocked_prompt_is_not_tried_again(user):
    models = Models(streams=[[blocked()]])  # a second call would find no stream

    reply, _ = turn(user, models, "hello")

    assert reply == EMPTY_REPLY
    assert len(models.stream_configs) == 1


def test_an_empty_reply_after_tools_is_tried_again(user):
    models = Models(
        streams=[
            [response(call("transfer_to_notes", instruction="List my notes"))],
            [response(call("list_notes"))],
        ],
        replies=[empty(), response(text("You have no notes."))],
    )

    reply, _ = turn(user, models, "list my notes")

    assert reply == "You have no notes."


def test_an_empty_reply_after_another_agent_starts_a_new_paragraph(user):
    models = Models(streams=[
        [response(call("transfer_to_notes", instruction="List my notes"),
                  call("transfer_to_tasks", instruction="List my tasks"))],
        [response(text("You have no notes."))],
        [empty()],
        [empty()],
    ])

    reply, _ = turn(user, models, "list my notes and tasks")

    assert reply == f"You have no notes.\n\n{EMPTY_REPLY}"


def test_stop_during_an_empty_try_starts_no_retry(user):
    cancelled = threading.Event()
    models = Models(
        streams=[
            [response(call("transfer_to_notes", instruction="List my notes"))],
            [empty()],
        ],  # a retry would find no stream
        on_stream=lambda n: n == 2 and cancelled.set(),
    )

    with pytest.raises(TurnStopped):
        turn(user, models, "list my notes", cancelled=cancelled)

    assert len(models.stream_configs) == 2


def test_an_empty_reply_is_logged_without_any_text(user, caplog):
    models = Models(streams=[
        [response(call("transfer_to_notes", instruction="secret instruction"))],
        [response(types_thought("secret thinking"))],
        [response(text("Done."))],
    ])

    with caplog.at_level(logging.WARNING):
        turn(user, models, "secret message")

    lines = [r.getMessage() for r in caplog.records if "no text or tool call" in r.getMessage()]
    assert len(lines) == 1
    assert "attempt 1 of 2" in lines[0] and "thought parts: 1" in lines[0]
    assert "secret" not in caplog.text


def types_thought(value):
    from google.genai import types
    return types.Part(text=value, thought=True)


class TimesOut:
    """A stream that gets no answer in time, as aiohttp raises it."""

    def __init__(self, *first):
        self.first = first  # parts that arrive before the timeout

    def __iter__(self):
        yield from self.first
        raise TimeoutError


def test_a_timed_out_router_call_is_tried_again(user, caplog):
    # Seen live: one router call got no answer for 60 s and the turn failed.
    models = Models(streams=[TimesOut(), [response(text("Hi there!"))]])
    with caplog.at_level(logging.WARNING):
        reply, _ = turn(user, models, "hello")
    assert reply == "Hi there!"
    assert len(models.stream_configs) == 2
    assert "timed out" in caplog.text


def test_a_timed_out_specialist_call_is_tried_again(user):
    models = Models(streams=[
        [response(call("transfer_to_notes", instruction="List my notes"))],
        TimesOut(),
        [response(text("You have no notes."))],
    ])
    reply, _ = turn(user, models, "list my notes")
    assert reply == "You have no notes."


def test_a_call_that_streamed_text_is_not_tried_again(user):
    # A retry would repeat what the user already saw.
    models = Models(streams=[TimesOut(response(text("Hello, I"))), [response(text("again"))]])
    with pytest.raises(TimeoutError):
        turn(user, models, "hello")
    assert len(models.stream_configs) == 1


def test_a_call_that_times_out_twice_fails(user):
    models = Models(streams=[TimesOut(), TimesOut(), [response(text("never"))]])
    with pytest.raises(TimeoutError):
        turn(user, models, "hello")
    assert len(models.stream_configs) == 2
