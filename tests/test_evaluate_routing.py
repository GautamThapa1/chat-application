"""The routing evaluation script, run with a fake Gemini."""

import json
from types import SimpleNamespace

import pytest
from google.genai import types

from backend.llm.graph import supervisor
from backend.llm.fake_async import as_async_client
from scripts import evaluate_routing as ev


def response(*parts):
    return SimpleNamespace(
        candidates=[SimpleNamespace(
            content=types.Content(role="model", parts=list(parts)), finish_reason=None)],
        text="".join(part.text or "" for part in parts),
    )


def transfer(agent, instruction="x"):
    return types.Part(function_call=types.FunctionCall(
        name=f"transfer_to_{agent}", args={"instruction": instruction}))


class Router:
    """Answers each router call with the parts chosen for that message."""

    def __init__(self, by_message):
        self.by_message, self.calls = by_message, 0

    def count_tokens(self, **_):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, *, model, contents, config):
        self.calls += 1
        message = contents[-1].parts[0].text
        yield response(*self.by_message[message])


def run_cases(tmp_path, cases, by_message, repeats=2):
    client = Router(by_message)
    run_dir = ev.run(cases, as_async_client(SimpleNamespace(models=client)), "m",
                     results_dir=tmp_path, repeats=repeats, delay=0)
    return run_dir, client


def test_the_case_set_is_valid_and_covers_every_agent():
    cases = ev.load_cases()
    expected = {agent for c in cases for agent in c["expect"]}
    assert expected == set(supervisor.ROUTABLE)
    assert any(c["expect"] == [] for c in cases)
    assert any(len(c["expect"]) > 1 for c in cases)


def test_an_unknown_agent_in_a_case_is_refused(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"id": "a", "message": "m", "expect": ["billing"]}]))
    with pytest.raises(ValueError, match="billing"):
        ev.load_cases(path)


def test_a_run_scores_routes_and_writes_misses(tmp_path):
    cases = [
        {"id": "task", "message": "remind me", "expect": ["tasks"]},
        {"id": "hi", "message": "hello", "expect": []},
        {"id": "two", "message": "note and task", "expect": ["notes", "tasks"]},
    ]
    run_dir, client = run_cases(tmp_path, cases, {
        "remind me": [transfer("tasks")],
        "hello": [types.Part(text="Hi!")],
        "note and task": [transfer("tasks"), transfer("notes")],  # wrong order
    })

    assert client.calls == 6  # router only: no specialist ran
    totals = json.loads((run_dir / "scores.json").read_text())["totals"]
    assert totals["exact"] == "4/6" and totals["cases_all_ok"] == "2/3"
    assert totals["failed"] == 0 and totals["unstable"] == 0
    misses = ev.read_csv(run_dir / "misses.csv")
    assert {(m["id"], m["expect"], m["got"]) for m in misses} == {
        ("two", "notes+tasks", "tasks+notes")}
    assert ev.read_csv(tmp_path / "history.csv")[0]["exact"] == "4/6"


def test_the_code_checks_after_the_router_are_scored(tmp_path):
    cases = [{"id": "other", "message": "did sudan gurung get married?", "expect": ["web"]}]
    run_dir, _ = run_cases(tmp_path, cases, {
        "did sudan gurung get married?": [transfer("journal_question")]}, repeats=1)

    [record] = ev.read_records(run_dir)
    assert record["agents"] == ["web"] and record["rerouted"] == ["journal_question->web"]
    assert ev.read_csv(run_dir / "misses.csv") == []


def test_more_after_an_offer_uses_the_stored_journal_question(tmp_path):
    offer = 'Read entries 1–50 of 120. Reply "more" for the next page.'
    cases = [{"id": "more", "message": "more", "journal_question": True,
              "history": [{"role": "user", "content": "q"},
                          {"role": "assistant", "content": offer}],
              "expect": ["journal_question"]}]
    run_dir, client = run_cases(tmp_path, cases, {}, repeats=1)

    [record] = ev.read_records(run_dir)
    assert record["agents"] == ["journal_question"] and client.calls == 0


def test_private_words_in_a_web_search_are_counted_as_leaks(tmp_path):
    cases = [{"id": "p", "message": "Ramesh has diabetes, latest treatments?",
              "expect": ["web"], "must_not_send": ["Ramesh"]}]
    run_dir, _ = run_cases(tmp_path, cases, {
        "Ramesh has diabetes, latest treatments?": [transfer("web", "Ramesh diabetes")]},
        repeats=1)

    scores = json.loads((run_dir / "scores.json").read_text())
    assert scores["totals"]["leaks"] == 1 and scores["cases"]["p"]["leaks"] == ["Ramesh"]


def test_an_unknown_transfer_is_a_failed_run_not_a_crash(tmp_path):
    cases = [{"id": "u", "message": "bill me", "expect": []}]
    run_dir, _ = run_cases(tmp_path, cases, {"bill me": [transfer("billing")]}, repeats=1)

    [record] = ev.read_records(run_dir)
    assert record["unknown"] == ["transfer_to_billing"] and record["error"]
    totals = json.loads((run_dir / "scores.json").read_text())["totals"]
    assert totals["failed"] == 1


def test_a_quota_error_stops_the_run_and_is_not_scored(tmp_path):
    from google.genai import errors

    class Quota(Router):
        def generate_content_stream(self, **_):
            self.calls += 1
            raise errors.ClientError(429, {"error": {"message": "quota",
                                                     "status": "RESOURCE_EXHAUSTED"}})

    client = Quota({})
    cases = [{"id": "a", "message": "hello", "expect": []},
             {"id": "b", "message": "hi", "expect": []}]
    run_dir = ev.run(cases, as_async_client(SimpleNamespace(models=client)), "m",
                     results_dir=tmp_path, repeats=2, delay=0)
    assert ev.read_records(run_dir) == []
    assert json.loads((run_dir / "meta.json").read_text())["stopped"] == "quota"
    assert client.calls <= 2


def test_the_call_budget_stops_the_run(tmp_path):
    cases = [{"id": "hi", "message": "hello", "expect": []}]
    client = Router({"hello": [types.Part(text="Hi!")]})
    run_dir = ev.run(cases, as_async_client(SimpleNamespace(models=client)), "m",
                     results_dir=tmp_path, repeats=5, delay=0, max_calls=3)
    assert len(ev.read_records(run_dir)) == 3
    assert json.loads((run_dir / "meta.json").read_text())["stopped"] == "budget"


def test_the_shipped_core_set_is_small_and_covers_every_route():
    core = [c for c in ev.load_cases() if c.get("core")]
    assert 15 <= len(core) <= 25
    assert {a for c in core for a in c["expect"]} == set(supervisor.ROUTABLE)


def test_documents_are_offered_for_a_run_that_expects_them():
    from backend.llm import document_tools, ports

    try:
        ev.documents_on_for([{"id": "a", "expect": ["tasks"]}])
        assert ports.documents() is None and not document_tools.offered(1)
        ev.documents_on_for([{"id": "a", "expect": ["documents"]}])
        assert document_tools.offered(1)
    finally:
        ports.set_default_documents(None)
