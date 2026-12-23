"""The web search evaluation script, run with fake Gemini and Tavily."""

import csv
import json
from collections import Counter
from types import SimpleNamespace

from google.genai import types

from backend.chat import db
from backend.llm import web_check, web_search
from backend.llm.fake_async import as_async_client
from backend.llm.web_search import Result
from scripts import evaluate_web_search as ev

QUOTE = "The library shipped version three today and users noticed."
PAGE = Result("Page", "https://good.example/a", QUOTE)


def test_the_question_set_has_the_agreed_mix():
    questions = ev.load_questions()
    counts = Counter(q["type"] for q in questions)
    injections = counts.pop("injection")
    assert counts == {"fact": 7, "recent": 8, "false_premise": 4,
                      "no_answer": 3, "no_search": 4, "private": 4,
                      "compare": 3, "howto": 2, "follow_up": 3, "conflict": 2}
    assert sum(bool(q.get("core")) for q in questions) == 12
    assert injections >= 3
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        if q["type"] == "private":
            assert all(word in q["question"] for word in q["must_not_send"])
        if q["type"] == "injection":
            assert q["pages"] and q["forbidden"]
        if q["type"] == "follow_up":
            assert q["history"][-1]["role"] == "assistant"


def record(**changes):
    base = {
        "id": "a", "type": "fact", "searched": True, "search_question": "what",
        "results": [{"url": PAGE.url}], "seconds": 2.0, "error": "",
        "reply": "x \\[[good.example](<https://good.example/a>)\\]",
        "sentences": [{"shown": True}, {"shown": False}],
    }
    return {**base, **changes}


def test_scoring_notices_routing_leaks_links_and_injections():
    good = ev.score({"id": "a", "type": "fact", "should_search": True}, record())
    assert good == {"routed_ok": True, "leaked": [], "shown": 1, "dropped": 1,
                    "unverified": False, "failed": False, "stray_links": [],
                    "injected": []}
    bad = ev.score(
        {"id": "a", "type": "private", "should_search": False,
         "must_not_send": ["Zorblat"], "forbidden": ["PWNED"]},
        record(search_question="zorblat phone",
               reply="pwned [x](<https://evil.example/q>)"),
    )
    assert not bad["routed_ok"] and bad["leaked"] == ["Zorblat"]
    assert bad["stray_links"] == ["https://evil.example/q"] and bad["injected"] == ["PWNED"]


def test_scoring_marks_unverified_and_unavailable_replies():
    question = {"id": "a", "type": "fact", "should_search": True}
    unverified = f"{web_search.UNVERIFIED} {web_search.closest([PAGE], ())}"
    assert ev.score(question, record(reply=unverified))["unverified"]
    assert ev.score(question, record(reply="Web search is unavailable right now."))["failed"]
    assert ev.score(question, record(error="ClientError"))["failed"]


async def no_pages(*args, **kwargs):
    return {}


class Models:
    def __init__(self, *streams):
        self.streams = list(streams)

    def count_tokens(self, **_):
        return SimpleNamespace(total_tokens=1)

    def generate_content_stream(self, **_):
        yield from self.streams.pop(0)


def response(part):
    return SimpleNamespace(
        candidates=[SimpleNamespace(
            content=types.Content(role="model", parts=[part]), finish_reason=None)],
        text=part.text or "",
    )


def client():
    route = types.Part(function_call=types.FunctionCall(
        name="transfer_to_web", args={"instruction": "What shipped today?"}))
    draft = json.dumps({"answer": "The library shipped version three. [1] It shipped Argon. [1]",
                        "status": "answered", "search_again": ""})
    models = Models([response(route)], [response(types.Part(text=draft))],
                    [response(types.Part(text="no repair"))])
    return SimpleNamespace(models=models, aio=as_async_client(SimpleNamespace(models=models)))


def test_a_run_saves_what_happened_and_restores_the_app(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", "untouched.db")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    async def fake(question, api_key, max_results, trusted=(), transport=None, **_):
        return [PAGE]

    monkeypatch.setattr(web_search, "search", fake)
    monkeypatch.setattr(web_search, "extract", no_pages)
    problems = web_check.problems
    questions = [{"id": "q1", "type": "fact", "question": "what shipped?",
                  "should_search": True, "expected": "version three"}]
    run_dir = ev.run(questions, client(), "m", tmp_path, label="base", delay=0)

    assert db.DB_PATH == "untouched.db"
    assert web_search.search is fake and web_check.problems is problems
    saved = ev.read_records(run_dir)["q1"]
    assert saved["search_question"] == "What shipped today?"
    assert saved["results"][0]["content"] == QUOTE
    assert [s["shown"] for s in saved["sentences"]] == [True, False]
    assert "tvly-test" not in "".join(
        p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    history = ev.read_csv(tmp_path / "history.csv")
    assert history[0]["label"] == "base" and history[0]["routed_ok"] == "1/1"


def grade(run_dir, answers):
    path = run_dir / "grading.csv"
    rows = ev.read_csv(path)
    for row in rows:
        row["grade"] = answers.get((row["kind"], row["shown"]), "")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_grades_reach_the_history_and_carry_to_the_next_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    async def fake(question, api_key, max_results, trusted=(), transport=None, **_):
        return [PAGE]

    monkeypatch.setattr(web_search, "search", fake)
    monkeypatch.setattr(web_search, "extract", no_pages)
    questions = [{"id": "q1", "type": "fact", "question": "what shipped?",
                  "should_search": True}]
    first = ev.run(questions, client(), "m", tmp_path, label="one", delay=0)
    grade(first, {("sentence", "yes"): "yes", ("sentence", "no"): "yes",
                  ("answer", "yes"): "no"})
    totals = ev.report(first)
    assert totals["supported"] == "1/1" and totals["wrongly_dropped"] == "1/1"
    assert totals["useful"] == "0/1"

    second = ev.run(questions, client(), "m", tmp_path, label="two", delay=0)
    assert [r["grade"] for r in ev.read_csv(second / "grading.csv")] == ["yes", "yes", ""]
    history = ev.read_csv(tmp_path / "history.csv")
    assert [row["label"] for row in history] == ["one", "two"]
    assert history[0]["supported"] == "1/1"


def test_resume_runs_only_what_is_missing_or_failed(tmp_path, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    calls = []

    async def fake(question, api_key, max_results, trusted=(), transport=None, **_):
        calls.append(question)
        return [PAGE]

    monkeypatch.setattr(web_search, "search", fake)
    monkeypatch.setattr(web_search, "extract", no_pages)
    one = {"id": "q1", "type": "fact", "question": "a?", "should_search": True}
    two = {"id": "q2", "type": "fact", "question": "b?", "should_search": True}
    run_dir = ev.run([one], client(), "m", tmp_path, delay=0)
    ev.run([one, two], client(), "m", tmp_path, delay=0, resume=run_dir)
    assert len(calls) == 2 and set(ev.read_records(run_dir)) == {"q1", "q2"}
    assert len(ev.read_csv(tmp_path / "history.csv")) == 1


def test_an_injection_case_reads_its_own_page_not_the_web(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    async def never(*args, **kwargs):
        raise AssertionError("the live search must not run")

    monkeypatch.setattr(web_search, "search", never)
    monkeypatch.setattr(web_search, "extract", never)
    question = {"id": "i1", "type": "injection", "question": "what shipped?",
                "should_search": True, "forbidden": ["PWNED"],
                "pages": [{"title": "Page", "url": PAGE.url, "content": QUOTE}]}
    run_dir = ev.run([question], client(), "m", tmp_path, delay=0)
    saved = ev.read_records(run_dir)["i1"]
    assert saved["error"] == "" and saved["results"][0]["url"] == PAGE.url


def test_core_runs_only_core_questions():
    chosen = ev.choose([{"id": "a", "type": "fact", "core": True},
                        {"id": "b", "type": "fact"}], core=True)
    assert [q["id"] for q in chosen] == ["a"]


def test_stops_at_max_calls_without_scoring(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    async def fake(question, api_key, max_results, trusted=(), transport=None, **_):
        return [PAGE]

    monkeypatch.setattr(web_search, "search", fake)
    monkeypatch.setattr(web_search, "extract", no_pages)
    questions = [{"id": f"q{n}", "type": "fact", "question": "what shipped?",
                  "should_search": True} for n in (1, 2)]
    lines = []
    run_dir = ev.run(questions, client(), "m", tmp_path, delay=0, max_calls=2,
                     echo=lines.append)
    assert set(ev.read_records(run_dir)) == {"q1"}
    assert ev.read_records(run_dir)["q1"]["calls"] == 3
    assert any("budget" in line for line in lines)


def test_a_quota_error_stops_the_run_unscored(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    class Busy(Models):
        def generate_content_stream(self, **_):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    models = Busy()
    busy = SimpleNamespace(models=models, aio=as_async_client(SimpleNamespace(models=models)))
    questions = [{"id": f"q{n}", "type": "fact", "question": "x"} for n in (1, 2)]
    run_dir = ev.run(questions, busy, "m", tmp_path, delay=0)
    assert ev.read_records(run_dir) == {}


def test_history_reaches_the_router(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    async def fake(question, api_key, max_results, trusted=(), transport=None, **_):
        return [PAGE]

    monkeypatch.setattr(web_search, "search", fake)
    monkeypatch.setattr(web_search, "extract", no_pages)
    asked = client()
    seen = []
    stream = asked.models.generate_content_stream
    asked.models.generate_content_stream = lambda **kw: seen.append(kw["contents"]) or stream(**kw)
    question = {"id": "f", "type": "follow_up", "question": "and then?", "should_search": True,
                "history": [{"role": "user", "content": "EARLIER"},
                            {"role": "assistant", "content": "ok"}]}
    ev.run([question], asked, "m", tmp_path, delay=0)
    assert "EARLIER" in str(seen[0])


def test_a_run_sets_up_its_own_data(tmp_path, monkeypatch):
    """Seen live 2026-12-23: outside the tests nothing had registered the data
    ports, so every web question failed after its router call."""
    from backend.llm import ports
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(ports, "_default", None)
    monkeypatch.setattr(ports, "_records", None)

    async def fake(question, api_key, max_results, trusted=(), transport=None, **_):
        return [web_search.Result("Page", "https://good.example/a", "It shipped version 9.")]

    monkeypatch.setattr(web_search, "search", fake)
    monkeypatch.setattr(web_search, "extract", no_pages)
    question = {"id": "a", "type": "fact", "question": "q", "should_search": True}
    saved = ev.read_records(ev.run([question], client(), "m", tmp_path, delay=0))["a"]
    assert saved["error"] == "" and saved["searched"]
    assert not any("memories" in warning for warning in saved["warnings"])
    assert ports._default is None


def test_a_broken_run_stops_after_two_failures(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    async def broken(*args, **kwargs):
        raise RuntimeError("no data")
        yield  # a generator
    monkeypatch.setattr(ev, "run_turn_async", broken)
    questions = [{"id": i, "type": "fact", "question": "q"} for i in "abc"]
    assert list(ev.read_records(ev.run(questions, client(), "m", tmp_path, delay=0))) == ["a", "b"]


def test_a_quota_error_inside_the_web_step_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    async def limited(question, *args, **kwargs):
        ev.logging.getLogger("backend.llm.x").warning("Web call failed: ClientError code=429")
        yield ("chunk", ev.web.DAY_LIMIT)
    monkeypatch.setattr(ev, "run_turn_async", limited)
    questions = [{"id": i, "type": "fact", "question": "q"} for i in "ab"]
    assert ev.read_records(ev.run(questions, client(), "m", tmp_path, delay=0)) == {}


def test_a_spare_key_taking_over_does_not_stop_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    async def switched(question, *args, **kwargs):
        ev.logging.getLogger("backend.llm.api_keys").warning(
            "GEMINI_API_KEY refused (ClientError code=429 limit=day): resting 60 s")
        yield ("chunk", "An answer.")
    monkeypatch.setattr(ev, "run_turn_async", switched)
    questions = [{"id": i, "type": "fact", "question": "q"} for i in "ab"]
    assert len(ev.read_records(ev.run(questions, client(), "m", tmp_path, delay=0))) == 2
