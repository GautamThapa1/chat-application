"""A reply that points at a card the turn did not make gets a fixed note.

Seen live: a regenerated "make that 5 stars" reply said "📚 Book change ready.
Press Apply on the card" after only listing the books, so no card was shown.
"""

from backend.llm import proposals
from backend.llm.turn_control import NO_CARD_NOTE, NO_CARD_ON_REGENERATE, TurnControl

CLAIM = "📚 Book change ready. Press Apply on the card to change it."


def _book_proposal():
    return proposals.new("book", "edit", {"title": "The Hobbit", "rating": 5},
                         record_id=1, base_version="v1", summary="The Hobbit")


def test_a_claimed_card_the_turn_did_not_make_gets_the_note():
    assert TurnControl().closing_text(CLAIM) == NO_CARD_NOTE


def test_on_regenerate_the_note_says_why():
    assert TurnControl(allow_writes=False).closing_text(CLAIM) == NO_CARD_ON_REGENERATE


def test_other_wordings_of_a_card_claim_are_caught():
    for reply in ("Your lunch and run records are ready to save on the cards.",
                  "🗑️ Delete card ready. Press Delete book on the card to delete it.",
                  "📔 Journal draft ready.",
                  "Updated to Monday; check the cards to save them.",
                  "Updated to Monday; check the card to save it.",
                  "Updated to Monday; ready to save."):
        assert TurnControl().closing_text(reply) == NO_CARD_NOTE, reply


def test_a_card_this_turn_made_needs_no_note():
    control = TurnControl()
    control.touch(_book_proposal())
    assert control.closing_text(CLAIM) == ""


def test_a_delete_card_this_turn_made_needs_no_note():
    control = TurnControl(clear_cards=["delete_note:4"])
    assert control.closing_text("Press Delete on the card to delete it.") == ""


def test_a_proposal_carried_from_earlier_but_not_touched_does_not_count():
    control = TurnControl()
    control.proposals.append(_book_proposal())  # carried, then left alone: it ends
    assert control.closing_text(CLAIM) == NO_CARD_NOTE


def test_a_reply_that_claims_no_card_gets_no_note():
    assert TurnControl().closing_text("You finished 2 books this year.") == ""


def test_the_reply_ends_with_what_the_tools_changed():
    control = TurnControl(changes=['Task "Pay rent": deadline a → b', 'Note "Boiler" added'])
    assert control.closing_text("Done.") == (
        '- Task "Pay rent": deadline a → b\n- Note "Boiler" added')


def test_a_repeated_line_is_shown_once():
    control = TurnControl(changes=["same", "same"])
    assert control.closing_text("Done.") == "- same"


def test_the_changes_come_after_the_no_card_note_and_before_the_offer():
    control = TurnControl(changes=["x"], skipped=["the rest"])
    text = control.closing_text("Your record is ready to save on the card.")
    assert text.index("I can only handle") < text.index(NO_CARD_NOTE) < text.index("- x")


def test_no_changes_adds_nothing():
    assert TurnControl().closing_text("Hello.") == ""


def test_a_long_list_of_changes_is_cut_with_a_count():
    control = TurnControl(changes=[f"line {n}" for n in range(11)])
    lines = control.closing_text("Done.").split("\n")
    assert lines[0] == "- line 0" and len(lines) == 9
    assert lines[-1] == "- and 3 more changes"


def test_a_journal_reply_that_says_the_entry_is_ready_to_confirm_is_a_claim():
    from backend.llm.turn_control import claims_a_card

    assert claims_a_card("Nice work. Your entry is ready to confirm.")
    assert claims_a_card("Your entry is waiting for you to confirm.")
    assert not claims_a_card("I confirmed the date with you earlier.")
