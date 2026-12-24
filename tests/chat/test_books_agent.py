"""Books read, in the agent and the cards (Task 8)."""

from datetime import date

import pytest

from backend.chat import db
from tests.proposal_testing import park, pending, save
from backend.orchestrator.records_client import client
from backend.llm import proposals
from backend.llm.graph import book_question
from tests.chat.test_supervisor import Models, call, response, text, tool_names, turn, user  # noqa: F401

DUNE = {"title": "Dune", "author": "Frank Herbert", "finished_on": "2026-12-10", "rating": 0}


@pytest.fixture(autouse=True)
def fresh_cache():
    book_question._cache.clear()
    yield
    book_question._cache.clear()


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "1")


def router_tools(user_id):
    models = Models(streams=[[response(text("Hi"))]])
    turn(user_id, models, "hello")
    return tool_names(models.stream_configs[0])


def test_router_offers_books_only_when_enabled(user, monkeypatch):
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    assert "transfer_to_books" not in router_tools(user)
    book_question._cache.clear()
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "1")
    tools = router_tools(user)
    assert {"transfer_to_books", "transfer_to_book_question"} <= set(tools)


def test_a_book_transfer_while_off_is_unknown(user, monkeypatch):
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    models = Models(streams=[[response(call("transfer_to_book_question", instruction="q"))]])
    with pytest.raises(Exception):
        turn(user, models, "which books did I read?")


def test_book_proposal_after_switch_off_is_refused(user, on, monkeypatch):
    chat = db.create_conversation(user, "A")["id"]
    card = park(user, chat, proposals.new("book", "create", DUNE, summary="Dune"))
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    with pytest.raises(db.InvalidInput, match="Books are turned off."):
        save(user, chat, card)
    assert [p["proposal_id"] for p in pending(user, chat)] == [card["proposal_id"]]
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "1")
    assert client().book_list(user) == ([], 0)


def test_saving_a_book_card_twice_saves_one_book(user, on):
    chat = db.create_conversation(user, "A")["id"]
    card = park(user, chat, proposals.new("book", "create", DUNE, summary="Dune"))
    first = save(user, chat, card)
    assert first["title"] == "Dune"
    assert save(user, chat, card) is None  # no longer pending
    from backend.orchestrator import record_logic
    assert record_logic.apply(user, chat, card, None) == first  # the key's answer
    assert client().book_list(user)[1] == 1


def test_book_question_reply_is_exact():
    found = [{**DUNE}, {**DUNE, "title": "Emma", "author": "Jane Austen",
                        "finished_on": "2026-12-02"}]
    assert book_question.reply_for(found, date(2026, 12, 1), date(2026, 12, 11)) == (
        "📚 2 books finished in 1–11 December 2026:\n"
        "- *Dune* by Frank Herbert (10 December 2026)\n"
        "- *Emma* by Jane Austen (2 December 2026)")
    assert book_question.reply_for(found[:1], date(2026, 12, 1), date(2026, 12, 11)) == (
        "📚 1 book finished in 1–11 December 2026:\n"
        "- *Dune* by Frank Herbert (10 December 2026)")


def test_book_question_shows_each_rating_as_stars():
    found = [{**DUNE, "rating": 4}, {**DUNE, "title": "Emma", "rating": 0}]
    lines = book_question.reply_for(found, None, None).splitlines()
    assert lines[1] == "- *Dune* by Frank Herbert (10 December 2026) ★★★★☆"
    assert lines[2] == "- *Emma* by Frank Herbert (10 December 2026)"  # not rated


def test_book_question_with_none_says_so(user, on):
    models = Models(streams=[[response(call(
        "transfer_to_book_question", instruction="q", period="custom",
        start="2026-12-01", end="2026-12-11"))]])
    reply, _ = turn(user, models, "which books did I finish?")
    assert reply == "No books finished in 1–11 December 2026."


def test_the_books_agent_drafts_a_card(user, on):
    chat = db.create_conversation(user, "A")["id"]
    models = Models(
        streams=[[response(call("transfer_to_books", instruction="Dune by Frank Herbert"))],
                 [response(call("propose_book_record", title="Dune", author="Frank Herbert",
                                date="2026-12-10"))]],
        replies=[response(text("📚 Book draft ready. Press Save on the card to keep it."))])
    turn(user, models, "I finished Dune by Frank Herbert on 2026-12-10", conversation_id=chat)
    [card] = pending(user, chat)
    assert card["type"] == "book" and card["fields"] == DUNE
    assert client().book_list(user) == ([], 0)


def test_book_card_saves_the_edited_fields(user, on):
    chat = db.create_conversation(user, "A")["id"]
    card = park(user, chat, proposals.new("book", "create", DUNE, summary="Dune"))
    saved = save(user, chat, card, {"title": "  Dune  Messiah ", "author": "Frank Herbert",
                                    "finished_on": "2026-12-10", "rating": 3})
    assert (saved["title"], saved["rating"]) == ("Dune Messiah", 3)
    books, total = client().book_list(user)
    assert total == 1 and (books[0]["title"], books[0]["rating"]) == ("Dune Messiah", 3)


def test_book_card_edit_with_a_future_date_is_refused(user, on):
    chat = db.create_conversation(user, "A")["id"]
    card = park(user, chat, proposals.new("book", "create", DUNE, summary="Dune"))
    with pytest.raises(db.InvalidInput, match="future"):
        save(user, chat, card, {**DUNE, "finished_on": "2999-01-01"})
    assert [p["proposal_id"] for p in pending(user, chat)] == [card["proposal_id"]]


def test_book_card_edits_while_off_are_refused(user, on, monkeypatch):
    chat = db.create_conversation(user, "A")["id"]
    card = park(user, chat, proposals.new("book", "create", DUNE, summary="Dune"))
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    with pytest.raises(db.InvalidInput, match="Books are turned off."):
        save(user, chat, card, {**DUNE, "title": "Dune Messiah"})
    assert [p["proposal_id"] for p in pending(user, chat)] == [card["proposal_id"]]


def test_a_retried_card_save_reports_what_was_saved(user, on):
    # A first Save stored edits A, but the graph never recorded it; a second
    # Save with edits B gets the key's answer, so it must report A.
    from backend.orchestrator import record_logic
    chat = db.create_conversation(user, "A")["id"]
    card = proposals.new("book", "create", DUNE, summary="Dune")
    first = record_logic.apply(user, chat, card, {**DUNE, "title": "Dune Messiah"})
    again = record_logic.apply(user, chat, card, {**DUNE, "title": "Emma"})
    assert again == first and again["title"] == "Dune Messiah"
    assert client().book_list(user)[1] == 1
