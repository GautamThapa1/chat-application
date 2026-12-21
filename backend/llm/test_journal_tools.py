"""The journal specialist offers drafts; nothing is saved without confirmation."""

from tests import records_data
import pytest

from tests.proposal_testing import add_journal_entry, journal_entries, tracker_records, tracker_totals

from backend.chat.grpc_test_support import make_user
from backend.chat import db, journal
from backend.orchestrator import record_logic
from backend.orchestrator.records_client import client
from tests.proposal_testing import pending
from backend.llm.journal_tools import today_for
from backend.llm import gemini_chat, proposals
from backend.llm.graph.supervisor import agent_prompt
from backend.llm.gemini_chat import dispatch_tool_call
from backend.llm.turn_control import TurnControl
from tests.chat import test_supervisor as sup

ENTRY = {"title": "Proposal done", "content": "Felt good.", "category": "work",
         "tags": ["client"]}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "jt.db"))
    monkeypatch.setenv("DATABASE_KEY", "journal-tools-key")
    db.init_db()
    return make_user("jt_user", "correct-horse")


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "A")["id"]


def call(user_id, name, args, control):
    return dispatch_tool_call(
        name, args, user_id, user_message="m", history=[], confirmation_token="t",
        control=control).response


def entries(user_id):
    return journal_entries(user_id)


def add(user_id, **changes):
    return add_journal_entry(user_id, {**ENTRY, "event_date": "2026-01-01", **changes})


def test_propose_saves_no_entry(user, chat):
    control = TurnControl(conversation_id=chat)
    result = call(user, "propose_journal_entry", ENTRY, control)
    assert result["status"] == "📔 Journal draft ready" and result["action"] == "create"
    assert result["event_date"]
    assert entries(user) == []
    assert [p["proposal_id"] for p in control.proposals] == [result["proposal_id"]]
    text = control.closing_text()
    assert text.startswith('- Journal draft "Proposal done" (work), ')  # what was drafted
    assert text.endswith('Journal draft "Proposal done" is waiting: reply "yes" to save it '
                         'or "no" to dismiss it.')


def test_two_drafts_offer_no_typed_answer(user, chat):
    control = TurnControl(conversation_id=chat)
    call(user, "propose_journal_entry", ENTRY, control)
    call(user, "propose_journal_entry", {**ENTRY, "title": "Other"}, control)
    text = control.closing_text()
    assert text.count("- Journal draft") == 2 and "waiting" not in text  # no typed answer


def test_sixth_draft_is_refused(user, chat):
    control = TurnControl(conversation_id=chat)
    results = [call(user, "propose_journal_entry", {**ENTRY, "title": f"T{n}"}, control)
               for n in range(6)]
    assert "error" in results[5] and len(control.proposals) == 5


def test_repeating_a_proposal_keeps_one_draft(user, chat):
    control = TurnControl(conversation_id=chat)
    first = call(user, "propose_journal_entry", ENTRY, control)
    again = call(user, "propose_journal_entry", ENTRY, control)
    assert first["proposal_id"] == again["proposal_id"] and len(control.touched) == 1


def test_dismissed_event_is_not_offered_again(user, chat):
    key = proposals.event_key(
        call(user, "propose_journal_entry", ENTRY, TurnControl(conversation_id=chat))[
            "event_date"], ENTRY["title"])
    control = TurnControl(conversation_id=chat, dismissed=[key])
    again = call(user, "propose_journal_entry", ENTRY, control)
    assert "dismissed" in again["error"] and control.proposals == []


@pytest.mark.parametrize("change", [
    {"date": "2999-01-01"}, {"category": "fun"}, {"title": " "},
])
def test_bad_proposals_go_back_to_the_model(user, chat, change):
    control = TurnControl(conversation_id=chat)
    result = call(user, "propose_journal_entry", {**ENTRY, **change}, control)
    assert "error" in result and control.proposals == []


@pytest.mark.parametrize("name, args", [
    ("delete_journal_entry", {"entry_id": 1}),
    ("update_journal_entry", {"entry_id": 1, "title": "x"}),
])
def test_regenerate_creates_no_draft(user, chat, name, args):
    add(user)
    control = TurnControl(conversation_id=chat, allow_writes=False)
    result = call(user, name, args, control)
    assert "error" in result and control.proposals == []


def test_edit_makes_a_draft_and_changes_nothing(user, chat):
    entry = add(user)
    result = call(user, "update_journal_entry", {"entry_id": entry, "content": "New"},
                  TurnControl(conversation_id=chat))
    assert result["action"] == "edit" and result["content"] == "New"
    assert result["before"]["content"] == "Felt good."
    assert record_logic.get_entry(user, entry)["content"] == "Felt good."


def test_delete_makes_a_draft_and_keeps_the_entry(user, chat):
    entry = add(user)
    control = TurnControl(conversation_id=chat)
    result = call(user, "delete_journal_entry", {"entry_id": entry}, control)
    assert result["action"] == "delete" and record_logic.get_entry(user, entry)
    assert "delete the entry" in control.closing_text()


@pytest.mark.parametrize("name", ["delete_journal_entry", "update_journal_entry"])
def test_another_users_entry_is_not_found(user, chat, name):
    other = make_user("other", "correct-horse")
    entry = add(other)
    args = {"entry_id": entry, **({"title": "x"} if name.startswith("update") else {})}
    assert call(user, name, args, TurnControl(conversation_id=chat)) == {
        "error": "Journal entry not found."}


def test_list_pages_past_50(user, chat):
    for n in range(60):
        add(user, title=f"E{n}")
    control = TurnControl(conversation_id=chat)
    first = call(user, "list_journal_entries", {}, control)
    second = call(user, "list_journal_entries", {"page": 2}, control)
    assert (first["total"], first["pages"], len(first["entries"])) == (60, 2, 50)
    assert len(second["entries"]) == 10
    assert not {e["id"] for e in first["entries"]} & {e["id"] for e in second["entries"]}
    assert "error" in call(user, "list_journal_entries", {"page": 3}, control)


def route(first, second):
    return [sup.response(sup.call(f"transfer_to_{first}", instruction="x"),
                         sup.call(f"transfer_to_{second}", instruction="x"))]


def test_one_message_creates_a_task_and_a_draft(user, chat):
    models = sup.Models(
        streams=[route("tasks", "journal"),
                 [sup.response(sup.call("create_task", title="Send invoice"))],
                 [sup.response(sup.call("propose_journal_entry", **ENTRY))]],
        replies=[sup.response(sup.text("Added.")), sup.response(sup.text("Save it?"))])
    reply, _ = sup.turn(user, models, "finished the proposal, remind me to invoice",
                        conversation_id=chat)
    assert [t["title"] for t in records_data.get_tasks(user)] == ["Send invoice"]
    assert len(pending(user, chat)) == 1 and entries(user) == []
    assert reply.endswith('"no" to dismiss it.')


@pytest.mark.parametrize("order", [("search", "journal"), ("journal", "search")])
@pytest.mark.parametrize("message, saved", [
    ("I tried the new café", 0), ("I tried the new café, remember I like it", 1),
])
def test_memory_in_a_journal_turn_needs_the_word(user, chat, order, message, saved):
    steps = {"search": sup.call("save_memory", title="Café", content="Likes it"),
             "journal": sup.call("propose_journal_entry", **ENTRY)}
    models = sup.Models(
        streams=[route(*order), [sup.response(steps[order[0]])],
                 [sup.response(steps[order[1]])]],
        replies=[sup.response(sup.text("A.")), sup.response(sup.text("B."))])
    sup.turn(user, models, message, conversation_id=chat)
    assert records_data.list_memories(user)[1] == saved
    assert len(pending(user, chat)) == 1


def test_prompt_offers_drafts_for_english_messages_only():
    prompt = " ".join(agent_prompt("journal").split())
    assert "in English" in prompt and "propose_journal_entry" in prompt
    assert "transfer_to_journal" in agent_prompt("router")


def regenerating(chat, **fields):
    return TurnControl(conversation_id=chat, allow_writes=False, **fields)


def test_regenerating_after_dismiss_offers_the_draft_again(user, chat):
    first = call(user, "propose_journal_entry", ENTRY, TurnControl(conversation_id=chat))
    control = regenerating(chat, dismissed=[
        proposals.event_key(first["event_date"], ENTRY["title"])])
    again = call(user, "propose_journal_entry", ENTRY, control)
    assert [p["proposal_id"] for p in control.proposals] == [again["proposal_id"]]
    assert control.dismissed == []
    assert 'reply "yes"' in control.closing_text()
    assert entries(user) == []


def test_regenerating_after_save_offers_no_second_copy(user, chat):
    add(user, event_date=today_for(user).isoformat())
    control = regenerating(chat)
    again = call(user, "propose_journal_entry", {**ENTRY, "date": ""}, control)
    assert "already saved" in again["error"] and control.proposals == []


DREAM = {"title": "Dream about Gandhi", "content": "I dreamed about Gandhi.",
         "category": "personal", "tags": []}


def turn_of(chat, *, regenerate=False, anchor=10, seed="s1"):
    """A turn on one message: Regenerate shares its anchor and seed."""
    return TurnControl(conversation_id=chat, allow_writes=not regenerate,
                       turn_anchor=anchor, create_seed=seed)


def save_card(user, chat, control):
    [card] = control.touched_proposals("journal")
    record_logic.apply(user, chat, card, None)


def test_regenerate_after_save_offers_no_copy_even_when_reworded(user, chat):
    # Seen live: "I dreamed about Gandhi", saved, then Regenerate drafted it
    # again under another title, and its Save made a second entry.
    first = turn_of(chat)
    call(user, "propose_journal_entry", DREAM, first)
    save_card(user, chat, first)
    again = turn_of(chat, regenerate=True)
    result = call(user, "propose_journal_entry", {**DREAM, "title": "Dreamed of Gandhi"}, again)
    assert "already saved" in result["error"] and again.proposals == []
    assert len(entries(user)) == 1


def test_regenerate_offers_the_draft_again_after_its_entry_was_deleted(user, chat):
    first = turn_of(chat)
    call(user, "propose_journal_entry", DREAM, first)
    save_card(user, chat, first)
    [entry] = entries(user)
    client().journal_delete(user, entry["id"], record_logic.entry_version(entry), "sidebar")
    again = turn_of(chat, regenerate=True)
    result = call(user, "propose_journal_entry", {**DREAM, "title": "Dreamed of Gandhi"}, again)
    assert "error" not in result


def test_another_message_may_journal_the_same_thing(user, chat):
    first = turn_of(chat)
    call(user, "propose_journal_entry", DREAM, first)
    save_card(user, chat, first)
    # A new message has its own anchor and seed; only Regenerate is checked.
    later = turn_of(chat, regenerate=True, anchor=12, seed="s2")
    result = call(user, "propose_journal_entry", {**DREAM, "title": "Dreamed of Gandhi"}, later)
    assert "error" not in result


def test_regenerating_an_edited_message_is_not_blocked_by_the_old_words(user, chat):
    # An edit keeps the turn's anchor and seed but says something else.
    first = turn_of(chat)
    say(user, "propose_journal_entry", DREAM, first, "I dreamed about Gandhi")
    save_card(user, chat, first)
    hike = {**DREAM, "title": "Hike", "content": "Went hiking."}
    say(user, "propose_journal_entry", hike, turn_of(chat), "I went hiking")
    again = turn_of(chat, regenerate=True)
    result = say(user, "propose_journal_entry", hike, again, "I went hiking")
    assert "error" not in result


def say(user_id, name, args, control, message):
    return dispatch_tool_call(name, args, user_id, user_message=message, history=[],
                              confirmation_token="t", control=control).response


def test_router_keeps_questions_about_others_out_of_the_journal():
    prompt = " ".join(agent_prompt("router").split())
    assert "Only about the user's own life" in prompt
    assert "another person" in prompt and "transfer_to_web" in prompt


def test_prompts_offer_drafts_only_for_the_users_own_experiences():
    for name in ("router", "journal"):
        prompt = " ".join(agent_prompt(name).split())
        assert "the user is the one who did or experienced it" in prompt, name
        assert "a reaction or comment" in prompt, name
        assert "just before his wedding lol" in prompt, name


def test_the_offer_line_names_the_entry_not_a_number(user, chat):
    control = TurnControl(conversation_id=chat)
    call(user, "propose_journal_entry", {**ENTRY, "title": "5km run"}, control)
    assert control.closing_text().endswith(
        'Journal draft "5km run" is waiting: reply "yes" to save it or "no" to dismiss it.')


@pytest.mark.parametrize("changes", [{"title": "Proposal done"}, {"content": "Felt good."}])
def test_an_edit_that_changes_nothing_makes_no_card(user, chat, changes):
    entry = add(user)
    result = call(user, "update_journal_entry", {"entry_id": entry, **changes},
                  TurnControl(conversation_id=chat))
    assert " already has " in result["error"]


def test_an_entry_id_alone_opens_the_entry_for_the_user_to_edit(user, chat):
    entry = add(user)
    control = TurnControl(conversation_id=chat)
    result = call(user, "update_journal_entry", {"entry_id": entry}, control)

    assert "error" not in result and "open on its card" in result["note"]
    [draft] = control.proposals
    assert draft["action"] == "edit" and draft["opened"] is True
    assert draft["fields"]["content"] == "Felt good."
    assert control.closing_text() == ""  # nothing to apply, so no "reply yes" line


def test_a_proposed_change_is_not_marked_unchanged(user, chat):
    entry = add(user)
    control = TurnControl(conversation_id=chat)
    call(user, "update_journal_entry", {"entry_id": entry, "content": "Felt great."}, control)
    [draft] = control.proposals
    assert draft["opened"] is False


def test_journal_prompt_lets_the_user_edit_an_entry_themselves():
    prompt = " ".join(agent_prompt("journal").split())
    assert "edit it themselves" in prompt and "only its entry_id" in prompt


def test_journal_prompt_lists_entries_when_the_user_has_not_said_which():
    prompt = " ".join(agent_prompt("journal").split())
    assert "has not said which entry" in prompt
    assert "cannot see tool results" in prompt and "numbered list" in prompt


def test_journal_prompt_explains_unsaved_drafts():
    prompt = " ".join(agent_prompt("journal").split())
    assert "A draft is not an entry yet" in prompt and "Edit button" in prompt
    assert "ask what to change" in prompt


def test_correcting_an_unsaved_draft_updates_it(user, chat):
    base = {"title": "5km run", "category": "personal"}
    earlier = TurnControl(conversation_id=chat)
    first = call(user, "propose_journal_entry",
                 {**base, "content": "Ran 5km.", "tags": ["run"]}, earlier)
    # The next message's turn carries the pending proposal (runner).
    control = TurnControl(conversation_id=chat, proposals=list(earlier.proposals))
    again = call(user, "propose_journal_entry",
                 {**base, "title": "5KM Run", "content": "Ran 5km in 25 minutes."}, control)
    assert again["proposal_id"] == first["proposal_id"]
    [draft] = control.touched_proposals()
    assert (draft["fields"]["title"], draft["fields"]["content"]) == (
        "5KM Run", "Ran 5km in 25 minutes.")
    assert draft["fields"]["tags"] == ["run"]  # kept when the correction names none


def test_an_edit_the_entry_already_matches_says_what_it_has(user, chat):
    entry = add(user)
    control = TurnControl(conversation_id=chat)
    result = call(user, "update_journal_entry", {"entry_id": entry, "title": "Proposal done"},
                  control)
    assert result["error"].startswith('"Proposal done" already has title Proposal done.')
    assert control.journal_errors == [result["error"]]
    assert control.touched_proposals("journal") == []


def test_an_edit_that_is_only_partly_new_still_makes_a_card(user, chat):
    entry = add(user)
    control = TurnControl(conversation_id=chat)
    result = call(user, "update_journal_entry",
                  {"entry_id": entry, "title": "Proposal done", "category": "personal"}, control)
    assert result["status"] == "📔 Journal draft ready" and control.journal_errors == []


def test_every_refusal_has_a_user_sentence_first_and_a_model_sentence_last(user, chat):
    from backend.llm.graph.nodes import _TO_THE_MODEL

    key = proposals.event_key(
        call(user, "propose_journal_entry", ENTRY, TurnControl(conversation_id=chat))[
            "event_date"], ENTRY["title"])
    dismissed = TurnControl(conversation_id=chat, dismissed=[key])
    call(user, "propose_journal_entry", ENTRY, dismissed)
    add(user, event_date=today_for(user).isoformat())
    saved = regenerating(chat)
    call(user, "propose_journal_entry", {**ENTRY, "date": ""}, saved)
    capped = TurnControl(conversation_id=chat)
    for n in range(6):
        call(user, "propose_journal_entry", {**ENTRY, "title": f"T{n}"}, capped)
    gone = TurnControl(conversation_id=chat)
    call(user, "update_journal_entry", {"entry_id": 999999, "title": "x"}, gone)
    for control in (dismissed, saved, capped, gone):
        [reason] = control.journal_errors
        shown = _TO_THE_MODEL.sub("", reason).strip()
        for words in ("The user", "Do not", "Say so", "Tell the user", "Ask the user"):
            assert words not in shown, (words, reason)
    assert _TO_THE_MODEL.sub("", dismissed.journal_errors[0]).startswith(
        "You dismissed this entry earlier.")
    assert _TO_THE_MODEL.sub("", saved.journal_errors[0]).startswith(
        "This entry is already saved.")
    assert "5 journal drafts" in _TO_THE_MODEL.sub("", capped.journal_errors[0])
    assert gone.journal_errors == ["Journal entry not found."]
