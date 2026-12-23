"""Questions answered only from journal entries."""

from tests import records_data
import json

import pytest

from backend.chat.grpc_test_support import make_user
from tests.proposal_testing import add_journal_entry, delete_journal_entry
from backend.chat import db, journal
# Loaded before `today_for` is replaced below: these copy it when first imported,
# and a copy of the fake one would stay for every later test in the process.
from backend.llm.graph import task_list, tracker_question  # noqa: F401
from backend.llm import journal_tools, web_search
from backend.llm.graph import supervisor
from backend.llm.fake_async import collect_turn
from backend.llm.turn_control import TurnControl
from tests.chat import test_supervisor as sup
from datetime import date
from types import SimpleNamespace


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "jq.db"))
    monkeypatch.setenv("DATABASE_KEY", "journal-question-key")
    monkeypatch.setattr(journal_tools, "today_for", lambda _user: date(2026, 12, 4))
    db.init_db()
    return make_user("jq_user", "correct-horse")


@pytest.fixture
def chat(user):
    return db.create_conversation(user, "A")["id"]


def add(user_id, title, day="2026-11-12", content="Body", category="work"):
    return add_journal_entry(user_id, {
        "title": title, "content": content, "event_date": day,
        "category": category, "tags": []})


class Models:
    """Router and journal reader. `routes` are the router's arguments, in order;
    `answers` are the reader's replies (dict, or raw text)."""

    def __init__(self, routes=(), answers=()):
        self.routes, self.answers = list(routes), list(answers)
        self.reads, self.router_calls = [], 0

    def count_tokens(self, **_):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        if config.tools:
            self.router_calls += 1
            args = self.routes.pop(0)
            if args is None:
                yield sup.response(sup.text("Router reply."))
            else:
                yield sup.response(sup.call(
                    "transfer_to_journal_question", instruction="x", **args))
            return
        self.reads.append((contents, config))
        answer = self.answers.pop(0)
        yield sup.response(sup.text(
            answer if isinstance(answer, str) else json.dumps(answer)))

    def read_text(self, index=-1):
        return "\n".join(p.text for c in self.reads[index][0] for p in c.parts)


def ask(user_id, chat_id, models, message="what did I get done last month?",
        history=(), **control):
    control.setdefault("can_confirm", True)
    events = collect_turn(
        message, SimpleNamespace(models=models), "m", list(history), user_id, "req",
        control=TurnControl(conversation_id=chat_id, **control))
    return "".join(e[1] for e in events if e[0] in ("chunk", "final"))


def test_answer_reads_only_the_period_and_names_sources(user, chat):
    inside = add(user, "Proposal", "2026-11-30")
    add(user, "December thing", "2026-12-01")
    models = Models([{"period": "last_month"}],
                    [{"answer": "You finished it.", "entry_ids": [inside, 9999]}])
    reply = ask(user, chat, models)
    assert reply == ("You finished it.\n\nSources: Proposal (30 November 2026)\n"
                     "Period: 1–30 November 2026.")
    assert "December thing" not in models.read_text()


def test_reader_sees_no_history_memories_or_other_users(user, chat):
    add(user, "Proposal")
    other = make_user("other", "correct-horse")
    add(other, "OTHERS SECRET")
    records_data.save_memory(user, "MEMORY SECRET", "x")
    models = Models([{"period": "all"}], [{"answer": "a", "entry_ids": []}])
    ask(user, chat, models, history=[
        {"role": "user", "content": "HISTORY SECRET"},
        {"role": "assistant", "content": "ok"}])
    assert "SECRET" not in models.read_text()
    assert not models.reads[0][1].tools


def test_topic_question_ranks_by_topic(user, chat):
    add(user, "Proposal", "2026-11-20")
    cafe = add(user, "New café", "2026-01-01", "Great coffee", "personal")
    models = Models([{"period": "all", "topic": "coffee"}],
                    [{"answer": "The new one.", "entry_ids": [cafe]}])
    assert "New café (1 January 2026)" in ask(user, chat, models, "which cafés have I liked?")


def test_no_entries_skips_the_reader(user, chat):
    models = Models([{"period": "last_month"}])
    assert ask(user, chat, models) == (
        "I found no journal entries about that for 1–30 November 2026.")
    assert models.reads == []


@pytest.mark.parametrize("answer, expected", [
    ({"answer": "guess", "entry_ids": []}, "I found no journal entries about that"),
    ({"answer": "guess", "entry_ids": [9999]}, "I found no journal entries about that"),
    ("not json guess", "I couldn't read your journal just now. Please try again."),
    ({"entry_ids": "x"}, "I couldn't read your journal just now. Please try again."),
])
def test_uncited_or_broken_answers_are_never_shown(user, chat, answer, expected):
    add(user, "Proposal")
    reply = ask(user, chat, Models([{"period": "all"}], [answer]))
    assert reply.startswith(expected) and "guess" not in reply


def test_a_bad_period_is_a_fixed_reply(user, chat):
    reply = ask(user, chat, Models([{"period": "fortnight"}]))
    assert reply == "I couldn't tell which dates you mean. Please give a period or dates."


def cite_first(models_ids):
    return {"answer": "Some.", "entry_ids": models_ids}


def test_pages_past_50(user, chat):
    ids = [add(user, f"E{n:03}") for n in range(120)][::-1]  # reading order
    models = Models([{"period": "all"}],
                    [cite_first([ids[0]]), cite_first([ids[50]]), cite_first([])])
    first = ask(user, chat, models)
    assert first.endswith('Read entries 1–50 of 120. Reply "more" for the next page.')
    add(user, "NEWCOMER")
    delete_journal_entry(user, ids[60])
    second = ask(user, chat, models, "more", history=offered())
    assert "Read entries 51–100 of 120" in second
    assert "NEWCOMER" not in models.read_text() and models.read_text().count("[id ") == 49
    third = ask(user, chat, models, "Next page.", history=offered())
    assert third.startswith("Nothing relevant in entries 101–120 of 120.")
    assert models.router_calls == 1


def test_regenerating_a_page_does_not_advance(user, chat):
    ids = [add(user, f"E{n:03}") for n in range(120)][::-1]
    models = Models([{"period": "all"}],
                    [cite_first([ids[0]]), cite_first([ids[50]]), cite_first([ids[50]]),
                     cite_first([ids[100]])])
    ask(user, chat, models)
    ask(user, chat, models, "more", history=offered())
    again = ask(user, chat, models, "more", can_confirm=False, history=offered())
    assert "51–100" in again
    assert "101–120" in ask(user, chat, models, "more", history=offered())


def test_more_without_a_question_goes_to_the_router(user, chat):
    models = Models([None])
    assert ask(user, chat, models, "more") == "Router reply."


def test_follow_up_gets_earlier_questions_and_cited_entries_in_order(user, chat):
    a = add(user, "Alpha", "2026-11-02")
    b = add(user, "Beta", "2026-11-01")
    models = Models(
        [{"period": "last_month"}, {"follow_up": True}],
        [{"answer": "EARLIER ANSWER", "entry_ids": [a, b]},
         {"answer": "Beta detail.", "entry_ids": [b]}])
    ask(user, chat, models)
    reply = ask(user, chat, models, "tell me more about the second one")
    text = models.read_text()
    assert "what did I get done last month?" in text and "EARLIER ANSWER" not in text
    assert f"1. [id {a}]" not in text or text.index("Alpha") < text.index("Beta")
    assert f"2. id {b}" in text
    assert "Beta (1 November 2026)" in reply


def test_follow_up_with_a_new_period_selects_afresh(user, chat):
    old = add(user, "Old", "2026-11-25")
    add(user, "Newer", "2026-12-02")
    models = Models(
        [{"period": "this_week"}, {"follow_up": True, "period": "last_week"}],
        [{"answer": "a", "entry_ids": []}, {"answer": "b", "entry_ids": [old]}])
    ask(user, chat, models)
    assert "Old (25 November 2026)" in ask(user, chat, models, "and the week before?")


def test_state_is_per_chat_reset_and_deleted(user, chat):
    entry = add(user, "Alpha")
    other_chat = db.create_conversation(user, "B")["id"]
    models = Models([{"period": "all"}], [cite_first([entry])])
    ask(user, chat, models, "my first question")
    assert journal.load_question(user, other_chat) is None
    assert journal.load_question(make_user("stranger", "correct-horse"), chat) is None
    assert journal.load_question(user, chat)["questions"] == ["my first question"]
    db.delete_conversation(user, chat)
    assert journal.load_question(user, chat) is None


def test_embedding_failure_falls_back_to_words(user, chat):
    cafe = add(user, "Café", content="coffee")
    models = Models([{"period": "all", "topic": "coffee"}], [cite_first([cafe])])
    assert "Sources: Café" in ask(user, chat, models)  # the fake cannot embed


def test_a_follow_up_keeps_the_page_so_more_still_works(user, chat):
    ids = [add(user, f"E{n:03}") for n in range(120)][::-1]
    models = Models([{"period": "all"}, {"follow_up": True}],
                    [cite_first([ids[0]]), cite_first([ids[0]]), cite_first([ids[50]])])
    ask(user, chat, models)
    assert "1–50 of 120" in ask(user, chat, models, "tell me more about that")
    assert "51–100 of 120" in ask(user, chat, models, "more", history=offered())


# --- follow-ups never read outside the new selection -------------------------

@pytest.mark.parametrize("narrow", [
    {"period": "last_week"},
    {"period": "custom", "start": "2020-01-01", "end": "2020-01-31"},
    {"category": "personal"},
])
def test_a_narrowed_follow_up_drops_cited_entries_outside_it(user, chat, narrow):
    outside = add(user, "THISWEEK", "2026-12-02")
    models = Models([{"period": "this_week"}, {"follow_up": True, **narrow}],
                    [cite_first([outside]), cite_first([outside])])
    ask(user, chat, models)
    reply = ask(user, chat, models, "and what about those?")
    assert reply.startswith("I found no journal entries about that")
    assert len(models.reads) == 1  # nothing left to read


def test_a_narrowed_follow_up_keeps_cited_entries_inside_it(user, chat):
    first = add(user, "Alpha", "2026-11-02")
    models = Models([{"period": "last_month"}, {"follow_up": True, "period": "last_month"}],
                    [cite_first([first]), cite_first([first])])
    ask(user, chat, models)
    reply = ask(user, chat, models, "tell me more about the first one")
    assert f"1. id {first}" in models.read_text() and "Sources: Alpha" in reply


# --- questions about others stay out of the journal --------------------------

@pytest.mark.parametrize("message, expected", [
    ("what did I get done this week?", True), ("which cafés have I liked?", True),
    ("show my entries about work", True), ("What did we log yesterday?", True),
    ("I've been where?", True), ("tell us about the journal", True),
    ("did sudan gurng got bitten by a dog", False), ("is Meera in Iceland?", False),
    ("did the US president visit?", False),
])
def test_about_the_user(message, expected):
    assert supervisor.about_the_user(message) is expected


@pytest.fixture
def web_searches(monkeypatch):
    seen = []

    async def fake(question, api_key, max_results, trusted=(), transport=None, **_):
        seen.append(question)
        return []

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(web_search, "search", fake)
    return seen


@pytest.mark.parametrize("args, searched", [
    ({"period": "all"}, "did sudan gurng got bitten by a dog"),  # the user's own words
    ({"follow_up": True}, "x"),  # the router's: a follow-up may not stand alone
])
def test_a_question_about_someone_else_is_searched_instead(user, chat, web_searches, args, searched):
    add(user, "Dog", content="bitten by a dog")
    models = Models([args])
    reply = ask(user, chat, models, "did sudan gurng got bitten by a dog")
    assert web_searches == [searched]
    assert "journal" not in reply and models.reads == []


def test_a_follow_up_without_self_words_stays_in_the_journal(user, chat, web_searches):
    entry = add(user, "Alpha", "2026-11-02")
    models = Models([{"period": "last_month"}, {"follow_up": True}],
                    [cite_first([entry]), cite_first([entry])])
    ask(user, chat, models)
    assert "Sources: Alpha" in ask(user, chat, models, "and the second one?")
    assert web_searches == []


def test_a_rerouted_journal_question_is_logged(user, chat, web_searches, caplog):
    caplog.set_level("INFO", logger="backend.llm")

    class Question(Models):
        def generate_content_stream(self, *, model, contents, config):
            yield sup.response(sup.call("transfer_to_journal_question", instruction="q"))

    ask(user, chat, Question(), "did sudan gurung get married?")
    [route] = [r.route for r in caplog.records if hasattr(r, "route")]
    assert route["agents"] == ["web"] and route["rerouted"] == ["journal_question->web"]


def test_paging_is_logged(user, chat, caplog):
    entry = add(user, "Alpha")
    models = Models([{"period": "all"}], [cite_first([entry])])
    ask(user, chat, models, "what did I do?")
    caplog.set_level("INFO", logger="backend.llm")
    caplog.clear()  # only the "more" turn
    ask(user, chat, models, "more", history=offered())
    [route] = [r.route for r in caplog.records if hasattr(r, "route")]
    assert route["page"] and route["agents"] == ["journal_question"]


def test_rerouting_never_adds_a_second_web_search(user, chat, web_searches):
    class Both(Models):
        def generate_content_stream(self, *, model, contents, config):
            yield sup.response(
                sup.call("transfer_to_web", instruction="first"),
                sup.call("transfer_to_journal_question", instruction="second"))

    ask(user, chat, Both(), "did sudan gurung get married?")
    assert web_searches == ["first"]


def offered(text='Read entries 1–50 of 120. Reply "more" for the next page.'):
    return [{"role": "user", "content": "q"}, {"role": "assistant", "content": text}]


def test_more_goes_to_the_journal_only_right_after_it_was_offered(user, chat):
    entry = add(user, "Alpha")
    models = Models([{"period": "all"}, None], [cite_first([entry])])
    ask(user, chat, models, "what did I do?")
    assert ask(user, chat, models, "more", history=offered("Light bends. Want more?")) == (
        "Router reply.")


def test_a_fourth_part_is_reported_not_silently_dropped(user, chat):
    models = sup.Models(streams=[[sup.response(*[
        sup.call(f"transfer_to_{name}", instruction="x")
        for name in ("notes", "tasks", "journal", "search")])]]
        + [[sup.response(sup.text("ok"))]] * 3)
    reply, _ = sup.turn(user, models, "my four things", conversation_id=chat)
    assert reply == (
        "ok\n\nok\n\nok\n\nI can only handle 3 parts of a message at once, so I did "
        "not do: search and memory. Please ask for that again.")


def test_three_parts_get_no_warning(user, chat):
    models = sup.Models(streams=[[sup.response(*[
        sup.call(f"transfer_to_{name}", instruction="x")
        for name in ("notes", "tasks", "journal")])]]
        + [[sup.response(sup.text("ok"))]] * 3)
    assert sup.turn(user, models, "my things", conversation_id=chat)[0] == "ok\n\nok\n\nok"


def test_topic_search_without_an_embedding_still_reads_every_entry(user, chat):
    cafe = add(user, "Espresso bar", content="Lovely")
    models = Models([{"period": "all", "topic": "coffee shops"}], [cite_first([cafe])])
    assert "Sources: Espresso bar" in ask(user, chat, models, "which coffee shops did I like?")
