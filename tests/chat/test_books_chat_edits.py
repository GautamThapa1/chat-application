"""Changing and deleting books from the chat: the tools only make cards, a card
saves with the version it was made from, and Regenerate makes no duplicate."""

import pytest

from backend.chat import db
from backend.llm import proposals
from backend.llm.gemini_chat import dispatch_tool_call
from backend.llm.turn_control import TurnControl
from backend.orchestrator import record_logic, record_proposals
from backend.orchestrator.records_client import client
from tests.chat.test_books_agent import DUNE, fresh_cache, on  # noqa: F401
from tests.chat.test_supervisor import user  # noqa: F401
from tests.proposal_testing import park, pending, save


def call(user_id, name, args, control, message="change my book"):
    return dispatch_tool_call(name, args, user_id, user_message=message, history=[],
                              confirmation_token="t", control=control).response


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "Books")["id"]


@pytest.fixture
def book(user, chat, on):
    return client().book_create(user, DUNE, "seed", chat)


def listed(user, chat):
    control = TurnControl(conversation_id=chat)
    found = call(user, "list_books", {}, control)
    return control, found


def test_list_books_gives_ids(user, chat, book):
    _, found = listed(user, chat)
    assert found["books"] == [{"book_id": book["id"], **DUNE}]


def test_update_book_makes_an_edit_card(user, chat, book):
    control, _ = listed(user, chat)
    result = call(user, "update_book", {"book_id": book["id"], "rating": 5}, control)
    assert result["status"] == "📚 Book change ready"
    [card] = control.touched_proposals("book")
    assert (card["action"], card["record_id"], card["base_version"]) == (
        "edit", book["id"], book["version"])
    assert card["fields"] == {**DUNE, "rating": 5}
    assert client().book_get(user, book["id"])["rating"] == 0  # nothing saved yet


def test_update_book_with_nothing_new_is_an_error(user, chat, book):
    control, _ = listed(user, chat)
    result = call(user, "update_book", {"book_id": book["id"], "title": "Dune"}, control)
    assert result["error"].startswith('"Dune" already has title Dune.')
    assert control.touched_proposals("book") == []


def test_a_book_id_not_listed_this_turn_is_refused(user, chat, book):
    control = TurnControl(conversation_id=chat)
    for name in ("update_book", "delete_book"):
        result = call(user, name, {"book_id": book["id"], "rating": 4}
                      if name == "update_book" else {"book_id": book["id"]}, control)
        assert "list_books" in result["error"]
    assert control.touched_proposals("book") == []


def test_delete_book_makes_a_delete_card(user, chat, book):
    control, _ = listed(user, chat)
    result = call(user, "delete_book", {"book_id": book["id"]}, control)
    assert result["status"].startswith("🗑️ Delete card ready")
    [card] = control.touched_proposals("book")
    assert (card["action"], card["fields"]) == ("delete", DUNE)
    assert client().book_get(user, book["id"]) is not None


def edit_card(user, chat, book, **changes):
    return park(user, chat, proposals.new(
        "book", "edit", {**DUNE, **changes}, record_id=book["id"],
        base_version=book["version"], summary="Dune"))


def test_saving_an_edit_card_updates_the_book(user, chat, book):
    card = edit_card(user, chat, book, rating=5)
    saved = save(user, chat, card)
    assert (saved["action"], saved["rating"]) == ("edit", 5)
    assert client().book_get(user, book["id"])["rating"] == 5


def test_an_edit_card_takes_the_cards_edits(user, chat, book):
    card = edit_card(user, chat, book, rating=5)
    save(user, chat, card, {**DUNE, "rating": 2, "title": " Dune  "})
    assert (client().book_get(user, book["id"])["title"],
            client().book_get(user, book["id"])["rating"]) == ("Dune", 2)


def test_an_edit_card_for_a_changed_book_is_refused(user, chat, book):
    card = edit_card(user, chat, book, rating=5)
    client().book_update(user, book["id"], {**DUNE, "rating": 1}, book["version"], "sidebar")
    with pytest.raises(db.InvalidInput, match="changed after the card was made"):
        save(user, chat, card)
    assert [p["proposal_id"] for p in pending(user, chat)] == [card["proposal_id"]]


def test_an_edit_card_for_a_deleted_book_is_refused(user, chat, book):
    card = edit_card(user, chat, book, rating=5)
    client().book_delete(user, book["id"], book["version"], "sidebar")
    with pytest.raises(db.InvalidInput, match="changed after the card was made"):
        save(user, chat, card)


def test_an_edit_card_while_books_are_off_says_so(user, chat, book, monkeypatch):
    card = edit_card(user, chat, book, rating=5)
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    with pytest.raises(db.InvalidInput, match="Books are turned off."):
        save(user, chat, card)


def test_saving_a_delete_card_deletes_the_book(user, chat, book):
    card = park(user, chat, proposals.new(
        "book", "delete", DUNE, record_id=book["id"], base_version=book["version"],
        summary="Dune"))
    saved = save(user, chat, card)
    assert saved["action"] == "delete"
    assert client().book_get(user, book["id"]) is None


def test_an_edit_card_lists_its_book_and_what_it_was(user, chat, book):
    edit_card(user, chat, book, rating=5)
    [card] = [record_proposals._card(c) for c in pending(user, chat)]
    assert (card["action"], card["record_id"], card["rating"]) == ("edit", book["id"], 5)
    assert card["before"] == DUNE


def test_regenerate_makes_no_card_for_a_book_saved_from_this_chat(user, chat, book):
    control = TurnControl(conversation_id=chat, allow_writes=False)
    result = call(user, "propose_book_record", {"title": "dune", "date": "2026-12-10"},
                  control, "finished dune")
    assert result["status"] == "Already saved"
    assert control.touched_proposals("book") == []


def test_regenerate_still_offers_a_book_not_saved(user, chat, on):
    control = TurnControl(conversation_id=chat, allow_writes=False)
    result = call(user, "propose_book_record", {"title": "Dune"}, control, "finished dune")
    assert result["status"] == "📚 Book draft ready"


def test_a_new_message_may_draft_a_saved_book_again(user, chat, book):
    control = TurnControl(conversation_id=chat)
    result = call(user, "propose_book_record", {"title": "Dune"}, control, "reread dune")
    assert result["status"] == "📚 Book draft ready"


def test_regenerate_makes_no_edit_or_delete_card(user, chat, book):
    control = TurnControl(conversation_id=chat, allow_writes=False)
    call(user, "list_books", {}, control)
    for args in ({"book_id": book["id"], "rating": 5}, {"book_id": book["id"]}):
        name = "update_book" if "rating" in args else "delete_book"
        assert "blocked while regenerating" in call(user, name, args, control)["error"]
    assert control.touched_proposals("book") == []


def test_cards_still_list_while_books_are_off(user, chat, book, monkeypatch):
    card = edit_card(user, chat, book, rating=5)
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    [listed_card] = pending(user, chat)
    assert listed_card["proposal_id"] == card["proposal_id"] and listed_card["before"] is None


def turn_of(chat, *, regenerate=False, anchor=10, seed="s1"):
    return TurnControl(conversation_id=chat, allow_writes=not regenerate,
                       turn_anchor=anchor, create_seed=seed)


def test_regenerate_makes_no_copy_of_a_book_saved_under_another_title(user, chat, on):
    first = turn_of(chat)
    call(user, "propose_book_record", {"title": "The Hobbit"}, first, "finished the hobbit")
    [card] = first.touched_proposals("book")
    record_logic.apply(user, chat, card, None)
    again = turn_of(chat, regenerate=True)
    result = call(user, "propose_book_record", {"title": "Hobbit"}, again, "finished the hobbit")
    assert result["status"] == "Already saved" and again.touched_proposals("book") == []
    assert client().book_list(user)[1] == 1


def test_regenerating_a_later_reread_still_offers_the_book(user, chat, on):
    first = turn_of(chat)
    call(user, "propose_book_record", {"title": "Dune"}, first, "finished dune")
    record_logic.apply(user, chat, first.touched_proposals("book")[0], None)
    reread = turn_of(chat, regenerate=True, anchor=12, seed="s2")
    result = call(user, "propose_book_record", {"title": "Dune"}, reread, "reread dune")
    assert result["status"] == "📚 Book draft ready"


def test_asking_for_what_the_book_already_has_says_so(user, chat, on):
    saved = client().book_create(user, {**DUNE, "rating": 4}, "seed", chat)
    control, _ = listed(user, chat)
    result = call(user, "update_book", {"book_id": saved["id"], "rating": 4}, control)
    assert result["error"].startswith('"Dune" already has rating 4.')
    assert control.book_errors == [result["error"]]
    assert control.touched_proposals("book") == []


def test_a_change_that_is_only_partly_new_still_makes_a_card(user, chat, on):
    saved = client().book_create(user, {**DUNE, "rating": 4}, "seed", chat)
    control, _ = listed(user, chat)
    result = call(user, "update_book",
                  {"book_id": saved["id"], "rating": 4, "author": "F. Herbert"}, control)
    assert result["status"] == "📚 Book change ready" and control.book_errors == []
    assert result["before"]["author"] == "Frank Herbert"


def test_a_refused_book_call_is_remembered_for_the_reply(user, chat, on):
    saved = client().book_create(user, DUNE, "seed", chat)
    control, _ = listed(user, chat)
    client().book_delete(user, saved["id"], saved["version"], "gone")  # removed since listed
    result = call(user, "delete_book", {"book_id": saved["id"]}, control)
    assert result["error"] == "That book was not found."
    assert control.book_errors == ["That book was not found."]
