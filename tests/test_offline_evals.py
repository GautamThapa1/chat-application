"""The offline evaluations, recorded from a fake Gemini."""

import json
import os

import pytest
from google.genai import types

from backend.llm.graph import supervisor
from scripts import offline_evals as ev


def reply(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=list(parts)))])


def text(value):
    return types.Part(text=value)


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


class Gemini:
    """Answers model calls in order. An exception in the list is raised."""

    def __init__(self, *answers):
        self.models, self.answers, self.calls = self, list(answers), 0

    def generate_content_stream(self, **_):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        yield reply(*answer)

    def embed_content(self, *, model, contents, config):
        self.calls += 1
        return types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=[1.0] + [0.0] * 767)])


NOTES = {"id": "notes-a", "message": "Save a note: the wifi is slow", "expect": ["notes"]}
TASKS = {"id": "tasks-a", "message": "Add a task to pay rent", "expect": ["tasks"], "core": True}
TO_NOTES = [call("transfer_to_notes", instruction="Save it.")]
TO_TASKS = [call("transfer_to_tasks", instruction="Add it.")]


def record(folder, cases, *answers, suite="routing", **options):
    client = Gemini(*answers)
    lines = []
    ev.record_suite(suite, cases, client, folder, delay=0, echo=lines.append, **options)
    return client, lines


def by_id(results):
    return {r.id: r for r in results}


def test_recorded_routes_replay_without_gemini(tmp_path):
    client, _ = record(tmp_path, [NOTES, TASKS], TO_NOTES, TO_TASKS)
    results = ev.run_suite("routing", tmp_path, [NOTES, TASKS])
    assert [(r.id, r.was, r.now, r.stale) for r in results] == [
        ("notes-a", True, True, False), ("tasks-a", True, True, False)]
    assert client.calls == 2 and ev.regressions(results) == []


def test_side_by_side_gives_the_same_results(tmp_path):
    record(tmp_path, [NOTES, TASKS], TO_NOTES, TO_NOTES)
    alone = ev.run_suite("routing", tmp_path, [NOTES, TASKS])
    assert ev.run_suite("routing", tmp_path, [NOTES, TASKS], jobs=2) == alone
    assert [r.now for r in alone] == [True, False]


def test_broken_routing_code_is_a_regression(tmp_path, monkeypatch, capsys):
    record(tmp_path, [NOTES], TO_NOTES)
    monkeypatch.setattr(supervisor, "known_agent", lambda name: None)
    results = ev.run_suite("routing", tmp_path, [NOTES])
    assert [r.id for r in ev.regressions(results)] == ["notes-a"]
    monkeypatch.setattr(ev, "RECORDINGS", tmp_path)
    monkeypatch.setattr(ev.SUITES["routing"], "load", lambda: [NOTES])
    monkeypatch.setenv("CI", "1")  # writes no record
    assert ev.main(["run", "--suite", "routing"]) == 1
    assert "notes-a" in capsys.readouterr().out


def test_a_known_miss_is_listed_and_does_not_fail(tmp_path):
    record(tmp_path, [NOTES], TO_TASKS)
    results = ev.run_suite("routing", tmp_path, [NOTES])
    assert ev.regressions(results) == []
    card = ev.scorecard({"routing": results})
    assert "Known misses" in card and "notes-a" in card


def test_a_changed_prompt_is_stale_not_a_regression(tmp_path, monkeypatch):
    record(tmp_path, [NOTES], TO_NOTES)
    real = supervisor.router_config

    def longer(*args, **kwargs):
        config = real(*args, **kwargs).model_copy()
        config.system_instruction = f"{config.system_instruction}\nBe quick."
        return config

    monkeypatch.setattr(supervisor, "router_config", longer)
    monkeypatch.setattr(supervisor, "known_agent", lambda name: None)
    (result,) = ev.run_suite("routing", tmp_path, [NOTES])
    assert result.stale is True and result.now is False
    assert ev.regressions([result]) == []
    assert "1 stale" in ev.scorecard({"routing": [result]})


def test_an_edited_case_is_stale(tmp_path):
    record(tmp_path, [NOTES], TO_NOTES)
    (result,) = ev.run_suite("routing", tmp_path, [{**NOTES, "expect": ["tasks"]}])
    assert result.stale is True and ev.regressions([result]) == []


def test_a_quota_error_keeps_what_is_done_and_leaves_no_part_file(tmp_path):
    _, lines = record(tmp_path, [NOTES, TASKS], TO_NOTES,
                      RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert [p.name for p in (tmp_path / "routing").iterdir()] == ["notes-a.json"]
    assert any("429" in line for line in lines)
    results = by_id(ev.run_suite("routing", tmp_path, [NOTES, TASKS]))
    assert results["tasks-a"].was is None and ev.regressions(results.values()) == []
    assert "Not recorded" in ev.scorecard({"routing": list(results.values())})


def test_a_busy_model_records_nothing_and_goes_on(tmp_path):
    record(tmp_path, [NOTES, TASKS], RuntimeError("503 UNAVAILABLE"), TO_TASKS)
    assert [p.name for p in (tmp_path / "routing").iterdir()] == ["tasks-a.json"]


def test_recording_again_only_does_what_is_missing(tmp_path):
    record(tmp_path, [NOTES], TO_NOTES)
    client, _ = record(tmp_path, [NOTES, TASKS], TO_TASKS)
    assert client.calls == 1
    client, _ = record(tmp_path, [NOTES, TASKS], stale=True)
    assert client.calls == 0
    edited = {**NOTES, "message": "Save a note: the wifi is fast"}
    client, _ = record(tmp_path, [edited, TASKS], TO_NOTES, stale=True)
    assert client.calls == 1


def test_each_case_gets_its_own_client_from_a_function(tmp_path):
    made = [Gemini(TO_NOTES), Gemini(TO_TASKS)]
    left = list(made)
    ev.record_suite("routing", [NOTES, TASKS], lambda: left.pop(0), tmp_path, delay=0,
                    echo=lambda line: None)
    assert [client.calls for client in made] == [1, 1]


def test_a_call_budget_stops_the_recording(tmp_path):
    client, _ = record(tmp_path, [NOTES, TASKS], TO_NOTES, TO_TASKS, max_calls=1)
    assert client.calls == 1


def test_the_developers_settings_do_not_change_a_replay(tmp_path, monkeypatch):
    news = {"id": "news-a", "message": "What is new in fastapi?", "expect": ["news"]}
    record(tmp_path, [news], [call("transfer_to_news", instruction="fastapi")])
    monkeypatch.setenv("NEWS_FEEDS", "")
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    monkeypatch.setenv("GEMINI_MODEL", "another")
    (result,) = ev.run_suite("routing", tmp_path, [news])
    assert (result.now, result.stale) == (True, False)
    assert os.environ["NEWS_FEEDS"] == "" and os.environ["RECORDS_BOOKS_ENABLED"] == "0"


def test_a_recording_holds_no_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "very-secret-key")
    record(tmp_path, [NOTES], TO_NOTES)
    saved = (tmp_path / "routing" / "notes-a.json").read_text()
    assert "very-secret-key" not in saved and "test-internal-token" not in saved
    assert set(json.loads(saved)) == {"case", "model", "recorded_at", "passed", "prompts",
                                      "calls", "vectors"}


# --- whole agent turns -------------------------------------------------------

def turn(case_id, message, expect, setup=None):
    return {"id": case_id, "message": message, "expect": expect, "setup": setup or {}}


MILK = turn("task-milk", "remind me to buy milk tomorrow", {"tools": ["create_task"], "tasks": 1})
MILK_ANSWERS = (
    [call("transfer_to_tasks", instruction="Add it.")],
    [call("create_task", title="Buy milk", due_at_local="2026-12-23T09:00")],
    [text("Task added.")],
)
WIFI = turn("note-wifi", "Save a note called Wifi: ask at the desk", {"tools": ["save_note"], "notes": 1})
WIFI_ANSWERS = (
    TO_NOTES, [call("save_note", title="Wifi", content="ask at the desk")], [text("Saved.")])


def agents(folder, cases, *answers, **options):
    return record(folder, cases, *answers, suite="agents", **options)


def test_tomorrow_is_still_tomorrow_a_year_later(tmp_path):
    with ev.replay.at(1_797_930_000):  # 2026-12-22
        _, lines = agents(tmp_path, [MILK], *MILK_ANSWERS)
    assert "task-milk: ok" in lines[0], lines
    with ev.replay.at(1_830_000_000):  # 2027-12
        (result,) = ev.run_suite("agents", tmp_path, [MILK])
    assert (result.now, result.stale) == (True, False), result


def test_each_case_starts_with_its_own_ids(tmp_path):
    seeded = {"notes": [["Old", "text"]]}
    first = turn("note-first", "Save a note called Wifi: ask at the desk", {"notes": 2}, seeded)
    delete = turn("note-delete", "Delete my note called Old",
                  {"tools": ["delete_note"], "notes": 1}, seeded)
    _, lines = agents(tmp_path, [first, delete], *WIFI_ANSWERS, TO_NOTES,
                      [call("search_notes", keyword="Old")], [call("delete_note", note_id=1)],
                      [text("Press Delete on the card.")])
    assert "ok" in lines[0] and "ok" in lines[1], lines
    for cases in ([first, delete], [delete]):
        assert all(r.now for r in ev.run_suite("agents", tmp_path, cases))


def test_a_memory_search_replays_its_embedding(tmp_path):
    case = turn("memory-find", "What do you remember about my allergy?",
                {"tools": ["search_memories"], "reply_has": ["peanuts"]},
                {"memories": [["Allergy", "peanuts"]]})
    client, lines = agents(tmp_path, [case], [call("transfer_to_search", instruction="Look.")],
                           [call("search_memories", keyword="allergy")], [text("Peanuts.")])
    assert "ok" in lines[0], lines
    saved = json.loads((tmp_path / "agents" / "memory-find.json").read_text())
    assert len(saved["vectors"]) == 1 and client.calls == 4
    (result,) = ev.run_suite("agents", tmp_path, [case])
    assert (result.now, result.stale) == (True, False), result


def test_a_broken_tool_is_a_regression_though_later_requests_changed(tmp_path, monkeypatch):
    from backend.llm import gemini_chat

    _, lines = agents(tmp_path, [WIFI], *WIFI_ANSWERS)
    assert "ok" in lines[0], lines
    from backend.orchestrator.llm_ports import RemoteData

    def broken(self, *_, **__):
        raise gemini_chat.ports.InvalidInput("Broken.")

    monkeypatch.setattr(RemoteData, "run_turn_create", broken)
    results = ev.run_suite("agents", tmp_path, [WIFI])
    assert [r.id for r in ev.regressions(results)] == ["note-wifi"]
    assert "InvalidInput: Broken." in results[0].reason


def test_one_call_too_many_or_too_few_fails_with_a_reason(tmp_path):
    agents(tmp_path, [WIFI], *WIFI_ANSWERS)
    path = tmp_path / "agents" / "note-wifi.json"
    saved = json.loads(path.read_text())
    path.write_text(json.dumps(saved | {"calls": saved["calls"][:2]}))
    (result,) = ev.run_suite("agents", tmp_path, [WIFI])
    assert not result.now and "ran out of recorded answers" in result.reason
    path.write_text(json.dumps(saved | {"calls": saved["calls"] + saved["calls"][-1:]}))
    (result,) = ev.run_suite("agents", tmp_path, [WIFI])
    assert not result.now and "1 recorded answers not used" in result.reason


# --- document search ---------------------------------------------------------

DOCS = {
    "documents": [{"title": "Lease", "pages": ["The rent is due on the fifth.",
                                               "Dogs are not allowed in the flat."]}],
    "answerable": [{"question": "When must I pay my landlord?", "quote": "fifth"},
                   {"question": "Are dogs allowed?", "quote": "Dogs"}],
    "unanswerable": ["Who won the cup?"],
}
_MEANING = {"rent": 0, "landlord": 0, "ogs": 1, "cup": 2}


class Embedder(Gemini):
    """Texts about the same thing point the same way."""

    def embed_content(self, *, model, contents, config):
        self.calls += 1
        axis = next(axis for word, axis in _MEANING.items() if word in str(contents))
        return types.EmbedContentResponse(embeddings=[types.ContentEmbedding(
            values=[1.0 if n == axis else 0.0 for n in range(768)])])


def test_document_search_replays_without_gemini(tmp_path):
    client = Embedder()
    ev.record_documents(DOCS, client, tmp_path, delay=0, echo=lambda line: None)
    assert client.calls == 5  # two passages, three questions
    results = ev.run_documents(tmp_path, DOCS)
    assert [(r.id, r.was, r.now, r.stale) for r in results] == [
        ("When must I pay my landlord?", True, True, False),
        ("Are dogs allowed?", True, True, False), ("Who won the cup?", True, True, False)]
    assert client.calls == 5


def test_a_worse_cutoff_is_a_regression(tmp_path, monkeypatch):
    ev.record_documents(DOCS, Embedder(), tmp_path, delay=0, echo=lambda line: None)
    monkeypatch.setattr(ev.evaluate_documents.search.limits, "min_score", lambda: 1.01)
    worse = ev.regressions(ev.run_documents(tmp_path, DOCS))
    assert [r.id for r in worse] == ["When must I pay my landlord?"]  # no word in common


def test_a_new_question_or_passage_is_stale(tmp_path):
    ev.record_documents(DOCS, Embedder(), tmp_path, delay=0, echo=lambda line: None)
    more = {**DOCS, "unanswerable": ["Who won the cup?", "Who lost the cup?"]}
    results = by_id(ev.run_documents(tmp_path, more))
    assert results["Who lost the cup?"].was is None
    assert results["Are dogs allowed?"].now is True
    edited = {**DOCS, "documents": [{"title": "Lease", "pages": [
        "The rent is due on the fifth.", "Dogs are not allowed."]}]}
    results = ev.run_documents(tmp_path, edited)
    assert all(r.stale for r in results) and ev.regressions(results) == []


def test_documents_never_recorded_do_not_fail(tmp_path):
    results = ev.run_documents(tmp_path, DOCS)
    assert {r.was for r in results} == {None} and ev.regressions(results) == []


# --- what may be excused, and what a recording may cost ------------------------

BOTH = turn("both", "Save a note called Wifi: ask at the desk, and add a task to pay rent",
            {"tools": ["save_note", "create_task"], "notes": 1, "tasks": 1})
BOTH_ANSWERS = (
    [*TO_NOTES, *TO_TASKS],
    [call("save_note", title="Wifi", content="ask at the desk")], [text("Saved.")],
    [call("create_task", title="Pay rent", due_at_local="")], [text("Task added.")])


@pytest.mark.parametrize("notes_becomes", [None, "tasks"])  # dropped, or handed to another
def test_a_broken_handoff_is_a_regression_not_a_new_prompt(tmp_path, monkeypatch, notes_becomes):
    _, lines = agents(tmp_path, [BOTH], *BOTH_ANSWERS)
    assert "ok" in lines[0], lines
    real = supervisor.known_agent
    monkeypatch.setattr(supervisor, "known_agent",
                        lambda name: notes_becomes if real(name) == "notes" else real(name))
    results = ev.run_suite("agents", tmp_path, [BOTH])
    assert [r.id for r in ev.regressions(results)] == ["both"], results


def test_only_a_prompt_the_case_used_makes_it_stale(tmp_path, monkeypatch):
    agents(tmp_path, [WIFI], *WIFI_ANSWERS)
    real = ev.shipped_prompts

    def changed(name):
        return lambda: {n: (p, h + "!") if n == name else (p, h)
                        for n, (p, h) in real().items()}

    monkeypatch.setattr(ev, "shipped_prompts", changed("tasks"))
    assert ev.run_suite("agents", tmp_path, [WIFI])[0].stale is False
    monkeypatch.setattr(ev, "shipped_prompts", changed("notes"))
    assert ev.run_suite("agents", tmp_path, [WIFI])[0].stale is True


class NoEmbeddings(Embedder):
    """Fails to embed the texts that contain `only`."""

    def __init__(self, error, *answers, only=""):
        super().__init__(*answers)
        self.error, self.only = error, only

    def embed_content(self, *, contents, **rest):
        if self.only in str(contents):
            self.calls += 1
            raise RuntimeError(self.error)
        return super().embed_content(contents=contents, **rest)


def test_a_failed_question_embedding_saves_no_document_recording(tmp_path):
    lines = []
    ev.record_documents(DOCS, NoEmbeddings("503 UNAVAILABLE", only="Are dogs"), tmp_path,
                        delay=0, echo=lines.append)
    assert list(tmp_path.iterdir()) == [] and "Nothing was saved" in lines[-1]


def test_a_hidden_quota_error_stops_the_recording(tmp_path):
    case = turn("memory-find", "What do you remember about my allergy?",
                {"tools": ["search_memories"]}, {"memories": [["Allergy", "peanuts"]]})
    client = NoEmbeddings("429 RESOURCE_EXHAUSTED", [call("transfer_to_search", instruction="x")],
                          [call("search_memories", keyword="allergy")], [text("Peanuts.")],
                          *WIFI_ANSWERS)
    lines = []
    ev.record_suite("agents", [case, WIFI], client, tmp_path, delay=0, echo=lines.append)
    assert not (tmp_path / "agents").exists() and any("429" in line for line in lines)
    assert len(client.answers) == len(WIFI_ANSWERS)  # the second case was not started


def test_the_call_budget_is_never_passed(tmp_path):
    client = Gemini(*BOTH_ANSWERS)
    ev.record_suite("agents", [BOTH], client, tmp_path, delay=0, max_calls=2,
                    echo=lambda line: None)
    assert client.calls == 2 and not (tmp_path / "agents").exists()


def test_the_memory_check_prompts_are_listed():
    # A recording that used an unlisted prompt cannot be judged stale or not.
    assert {"memory check", "memory rewrite"} <= set(ev.shipped_prompts())
