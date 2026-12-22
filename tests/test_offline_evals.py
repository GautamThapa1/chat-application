"""The offline evaluations, recorded from a fake Gemini."""

import json
import os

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


def test_broken_routing_code_is_a_regression(tmp_path, monkeypatch, capsys):
    record(tmp_path, [NOTES], TO_NOTES)
    monkeypatch.setattr(supervisor, "known_agent", lambda name: None)
    results = ev.run_suite("routing", tmp_path, [NOTES])
    assert [r.id for r in ev.regressions(results)] == ["notes-a"]
    monkeypatch.setattr(ev, "RECORDINGS", tmp_path)
    monkeypatch.setattr(ev.SUITES["routing"], "load", lambda: [NOTES])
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
    assert set(json.loads(saved)) == {"case", "model", "recorded_at", "passed", "calls", "vectors"}
