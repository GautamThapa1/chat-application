"""The journal specialist offers drafts; nothing is saved without confirmation."""

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db, journal, memory_store
from backend.llm import gemini_chat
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
    monkeypatch.setenv("AGENT_CHECKPOINTS", "0")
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
    return journal.get_entries(user_id, journal.matching_ids(user_id, None, None))


def add(user_id, **changes):
    conn = db.get_connection()
    try:
        with conn:
            return journal.save_entry(
                conn, user_id, {**ENTRY, "event_date": "2026-01-01", **changes})
    finally:
        conn.close()


def test_propose_saves_no_entry(user, chat):
    control = TurnControl(conversation_id=chat)
    result = call(user, "propose_journal_entry", ENTRY, control)
    assert result["status"] == "📔 Journal draft ready" and result["action"] == "create"
    assert result["event_date"]
    assert entries(user) == []
    assert [d["draft_id"] for d in journal.list_drafts(user, chat)] == [result["draft_id"]]
    assert control.closing_text() == (
        'Journal draft "Proposal done" is waiting: reply "yes" to save it '
        'or "no" to dismiss it.')


def test_two_drafts_offer_no_typed_answer(user, chat):
    control = TurnControl(conversation_id=chat)
    call(user, "propose_journal_entry", ENTRY, control)
    call(user, "propose_journal_entry", {**ENTRY, "title": "Other"}, control)
    assert control.closing_text() == ""


def test_sixth_draft_is_refused(user, chat):
    control = TurnControl(conversation_id=chat)
    results = [call(user, "propose_journal_entry", {**ENTRY, "title": f"T{n}"}, control)
               for n in range(6)]
    assert "error" in results[5] and len(journal.list_drafts(user, chat)) == 5


def test_repeating_a_proposal_keeps_one_draft(user, chat):
    control = TurnControl(conversation_id=chat)
    first = call(user, "propose_journal_entry", ENTRY, control)
    again = call(user, "propose_journal_entry", ENTRY, control)
    assert first["draft_id"] == again["draft_id"] and len(control.journal_drafts) == 1


def test_dismissed_event_is_not_offered_again(user, chat):
    control = TurnControl(conversation_id=chat)
    draft = call(user, "propose_journal_entry", ENTRY, control)
    assert journal.dismiss_draft(user, draft["draft_id"])
    again = call(user, "propose_journal_entry", ENTRY, TurnControl(conversation_id=chat))
    assert "dismissed" in again["error"] and journal.list_drafts(user, chat) == []


@pytest.mark.parametrize("change", [
    {"date": "2999-01-01"}, {"category": "fun"}, {"title": " "},
])
def test_bad_proposals_go_back_to_the_model(user, chat, change):
    result = call(user, "propose_journal_entry", {**ENTRY, **change},
                  TurnControl(conversation_id=chat))
    assert "error" in result and journal.list_drafts(user, chat) == []


@pytest.mark.parametrize("name, args", [
    ("delete_journal_entry", {"entry_id": 1}),
    ("update_journal_entry", {"entry_id": 1, "title": "x"}),
])
def test_regenerate_creates_no_draft(user, chat, name, args):
    add(user)
    result = call(user, name, args, TurnControl(conversation_id=chat, allow_writes=False))
    assert "error" in result and journal.list_drafts(user, chat) == []


def test_edit_makes_a_draft_and_changes_nothing(user, chat):
    entry = add(user)
    result = call(user, "update_journal_entry", {"entry_id": entry, "content": "New"},
                  TurnControl(conversation_id=chat))
    assert result["action"] == "edit" and result["content"] == "New"
    assert result["before"]["content"] == "Felt good."
    assert journal.get_entry(user, entry)["content"] == "Felt good."


def test_delete_makes_a_draft_and_keeps_the_entry(user, chat):
    entry = add(user)
    control = TurnControl(conversation_id=chat)
    result = call(user, "delete_journal_entry", {"entry_id": entry}, control)
    assert result["action"] == "delete" and journal.get_entry(user, entry)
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
    assert [t["title"] for t in db.get_tasks(user)] == ["Send invoice"]
    assert len(journal.list_drafts(user, chat)) == 1 and entries(user) == []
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
    assert memory_store.list_memories(user)[1] == saved
    assert len(journal.list_drafts(user, chat)) == 1


def test_prompt_offers_drafts_for_english_messages_only():
    prompt = " ".join(agent_prompt("journal").split())
    assert "in English" in prompt and "propose_journal_entry" in prompt
    assert "transfer_to_journal" in agent_prompt("router")


def regenerating(chat):
    return TurnControl(conversation_id=chat, allow_writes=False)


def test_regenerating_after_dismiss_offers_the_draft_again(user, chat):
    first = call(user, "propose_journal_entry", ENTRY, TurnControl(conversation_id=chat))
    journal.dismiss_draft(user, first["draft_id"])
    control = regenerating(chat)
    again = call(user, "propose_journal_entry", ENTRY, control)
    assert [d["draft_id"] for d in journal.list_drafts(user, chat)] == [again["draft_id"]]
    assert 'reply "yes"' in control.closing_text()
    assert entries(user) == []


def test_regenerating_keeps_the_pending_draft_offered(user, chat):
    first = call(user, "propose_journal_entry", ENTRY, TurnControl(conversation_id=chat))
    control = regenerating(chat)
    again = call(user, "propose_journal_entry", ENTRY, control)
    assert again["draft_id"] == first["draft_id"] and control.closing_text()


def test_regenerating_after_save_offers_no_second_copy(user, chat):
    first = call(user, "propose_journal_entry", ENTRY, TurnControl(conversation_id=chat))
    journal.confirm_draft(user, first["draft_id"])
    again = call(user, "propose_journal_entry", ENTRY, regenerating(chat))
    assert "already saved" in again["error"] and journal.list_drafts(user, chat) == []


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
    assert control.closing_text() == (
        'Journal draft "5km run" is waiting: reply "yes" to save it or "no" to dismiss it.')


@pytest.mark.parametrize("changes", [{"title": "Proposal done"}, {"content": "Felt good."}])
def test_an_edit_that_changes_nothing_makes_no_card(user, chat, changes):
    entry = add(user)
    result = call(user, "update_journal_entry", {"entry_id": entry, **changes},
                  TurnControl(conversation_id=chat))
    assert "Nothing to change" in result["error"]
    assert journal.list_drafts(user, chat) == []


def test_an_entry_id_alone_opens_the_entry_for_the_user_to_edit(user, chat):
    entry = add(user)
    control = TurnControl(conversation_id=chat)
    result = call(user, "update_journal_entry", {"entry_id": entry}, control)

    assert "error" not in result and result["unchanged"] is True
    [draft] = journal.list_drafts(user, chat)
    assert draft["action"] == "edit" and draft["unchanged"] is True
    assert draft["content"] == "Felt good."
    assert control.closing_text() == ""  # nothing to apply, so no "reply yes" line


def test_a_proposed_change_is_not_marked_unchanged(user, chat):
    entry = add(user)
    call(user, "update_journal_entry", {"entry_id": entry, "content": "Felt great."},
         TurnControl(conversation_id=chat))
    [draft] = journal.list_drafts(user, chat)
    assert draft["unchanged"] is False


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
    first = call(user, "propose_journal_entry",
                 {**base, "content": "Ran 5km.", "tags": ["run"]},
                 TurnControl(conversation_id=chat))
    again = call(user, "propose_journal_entry",
                 {**base, "title": "5KM Run", "content": "Ran 5km in 25 minutes."},
                 TurnControl(conversation_id=chat))
    assert again["draft_id"] == first["draft_id"]
    [draft] = journal.list_drafts(user, chat)
    assert (draft["title"], draft["content"]) == ("5KM Run", "Ran 5km in 25 minutes.")
    assert draft["tags"] == ["run"]  # kept when the correction names none
    journal.confirm_draft(user, draft["draft_id"])
    assert [e["content"] for e in entries(user)] == ["Ran 5km in 25 minutes."]
