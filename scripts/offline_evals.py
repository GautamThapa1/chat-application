"""Evaluate the app on recorded Gemini answers: no key, no network, no quota.

    uv run python scripts/offline_evals.py run
    uv run python scripts/offline_evals.py run --suite routing
    uv run python scripts/offline_evals.py record --suite routing --max-calls 110
    uv run python scripts/offline_evals.py record --suite routing --stale

`run` plays each case's recording to the real router, tools, cards and search,
and exits 1 if a case that passed when it was recorded fails now. It cannot
judge a new prompt or model: those cases show as stale, are not held against
the build, and need the live scripts (evaluate_*.py), then `record --stale`.

`record` calls live Gemini (GEMINI_API_KEY) and keeps the first answer, pass
or miss. Never record again only to make a failing case pass.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import secrets
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.chat import db, local_users  # noqa: E402
from backend.chat.grpc_test_support import make_user  # noqa: E402
from backend.llm import ports  # noqa: E402
from backend.llm.embeddings import DOCUMENT_TASK_TYPE, embed_text  # noqa: E402
from backend.llm.graph import book_question, journal_question, memory_check, supervisor, web  # noqa: E402
from backend.orchestrator import proposals as card_answers  # noqa: E402
from backend.orchestrator import records_client  # noqa: E402
from backend.orchestrator.llm_ports import RecordsAdapter  # noqa: E402
from backend.records import store as records_store  # noqa: E402
from scripts import (  # noqa: E402
    eval_documents_port, eval_ledger, evaluate_agents, evaluate_documents, evaluate_routing,
    replay,
)
from scripts.eval_budget import NEWS_EVAL_FEED, Budget, is_quota_error, pick  # noqa: E402
from tests.records_inprocess import InProcessStub  # noqa: E402

RECORDINGS = Path(__file__).with_name("recordings")
MODEL = "gemini-3.5-flash-lite"
# Throwaway databases in memory where there is a place for it: most of a
# case's time is otherwise spent waiting for the disk.
_MEMORY = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
# Fixed for every case, whatever the developer's .env says. An empty value also
# keeps .env from filling it in, so a replay has no key to call out with.
_SETTINGS = {
    "GEMINI_MODEL": MODEL, "GEMINI_EMBEDDING_MODEL": "gemini-embedding-001",
    "GEMINI_MAX_INPUT_TOKENS": "24000", "GEMINI_API_KEY": "", "TAVILY_API_KEY": "",
    "NEWS_FEEDS": NEWS_EVAL_FEED, "RECORDS_BOOKS_ENABLED": "1", "WEATHER_ENABLED": "1",
    "INTERNAL_SERVICE_TOKEN": "offline-evals",
    # Empty: the shipped cut-offs and limits.
    "DOCUMENT_MIN_SCORE": "", "DOCUMENT_MIN_KEYWORD": "",
    "DOCUMENT_MAX_EMBEDS_PER_DAY": "", "DOCUMENT_USER_EMBEDS_PER_DAY": "",
}


@dataclass(frozen=True)
class Result:
    id: str
    was: bool | None  # None: not recorded
    now: bool
    stale: bool = False
    reason: str = ""


def regressions(results: Iterable[Result]) -> list[Result]:
    return [r for r in results if r.was and not r.now and not r.stale]


# --- what a recording depends on ---------------------------------------------------

def shipped_prompts() -> dict[str, tuple[str, str]]:
    """Each agent's own system prompt, and a hash of it with its tools. What a
    turn adds (the date, the router's instruction) is left out: a change there
    is the code acting differently, which must be able to fail the build."""
    with _settings():
        configs = {
            "router": [supervisor.router_config(True)],
            "router with documents": [supervisor.router_config(True, True)],
            "web writer": [web.WRITER_CONFIG],
            "web repair": [web.REPAIR_CONFIG],
            "journal reader": [journal_question.READER_CONFIG],
            "memory check": [memory_check.CHECK_CONFIG],
            "memory rewrite": [supervisor.MEMORY_REWRITE_CONFIG],
        } | {name: [spec.tool_config, spec.final_config]
             for name, spec in supervisor.SPECIALIST_SPECS.items()}
    return {name: (str(found[0].system_instruction), replay.fingerprint(found))
            for name, found in configs.items()}


def _prompts_used(systems: Iterable[str]) -> dict[str, str]:
    """{agent: hash} of the shipped prompts these calls started with."""
    shipped, used = shipped_prompts(), {}
    for system in systems:
        names = [name for name, (prompt, _) in shipped.items() if system.startswith(prompt)]
        if not names:
            raise ValueError("A call used a prompt that shipped_prompts does not list.")
        name = max(names, key=lambda n: len(shipped[n][0]))
        used[name] = shipped[name][1]
    return used


def _stale(case: dict, saved: dict) -> bool:
    """The answers belong to an older case, model or prompt than today's."""
    if saved["case"] != case or saved["model"] != MODEL:
        return True
    shipped = shipped_prompts()
    return any(name not in shipped or shipped[name][1] != then
               for name, then in saved["prompts"].items())


# --- one case ------------------------------------------------------------------

@contextlib.contextmanager
def _settings() -> Iterator[None]:
    settings = _SETTINGS | {"DATABASE_KEY": secrets.token_hex(16)}
    before = {name: os.environ.get(name) for name in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextlib.contextmanager
def isolated(folder: Path) -> Iterator[int]:
    """Fresh chat and records databases with one user, records in this process;
    every default is put back."""
    paths = db.DB_PATH, records_store.DB_PATH
    before = (records_client._client, ports._default, ports._records, ports._documents,
              card_answers._backend, evaluate_agents._records_stub)
    db.DB_PATH, records_store.DB_PATH = str(folder / "chat.db"), str(folder / "records.db")
    stub = InProcessStub()
    evaluate_agents._records_stub = stub
    records_client.use(records_client.RecordsClient(stub))
    ports.set_default(evaluate_agents._ScriptData(stub))
    ports.set_default_records(RecordsAdapter())
    card_answers.use(evaluate_agents._LocalCards())
    local_users.forget_cache()
    book_question._cache.clear()
    try:
        db.init_db()
        records_store.init_db()
        yield make_user("eval_user")
    finally:
        db.DB_PATH, records_store.DB_PATH = paths
        client, data, records, documents, cards, evaluate_agents._records_stub = before
        records_client.use(client)
        ports.set_default(data)
        ports.set_default_records(records)
        card_answers.use(cards)
        ports.set_default_documents(documents)
        local_users.forget_cache()
        book_question._cache.clear()


def _route(case: dict, client: Any, user_id: int) -> tuple[str, list[str]]:
    # Offered in every case, as in a live run, so each is routed by the full prompt.
    eval_documents_port.use(eval_documents_port.FOR_ROUTING)
    record = asyncio.run(evaluate_routing.route_case(case, client.aio, MODEL, user_id))
    if evaluate_routing.passed(case, record):
        return record["error"], []
    return record["error"], ["routed to " + evaluate_routing._route_text(record["agents"])]


def _turn(case: dict, client: Any, user_id: int) -> tuple[str, list[str]]:
    record = asyncio.run(evaluate_agents.run_case(case, client, client.aio, MODEL, user_id))
    return record["error"], evaluate_agents.failed_checks(case["expect"], record)


@dataclass
class Suite:
    load: Callable[[], list[dict]]
    run: Callable[[dict, Any, int], tuple[str, list[str]]]  # (error, failed checks)
    delay: float  # seconds between live cases: 15 model calls a minute are free


SUITES = {
    "routing": Suite(evaluate_routing.load_cases, _route, 4.5),
    "agents": Suite(evaluate_agents.load_cases, _turn, 12.0),
}


DOCUMENTS = "documents"  # one recording for all its questions: see record_documents
NAMES = (*SUITES, DOCUMENTS)


def _play(suite: str, case: dict, client: Any, moment: int) -> tuple[str, list[str]]:
    with tempfile.TemporaryDirectory(dir=_MEMORY) as folder, replay.at(moment), \
            _settings(), isolated(Path(folder)) as user_id:
        return SUITES[suite].run(case, client, user_id)


def _replay(suite: str, case: dict, saved: dict) -> tuple[replay.Player, list[str]]:
    player = replay.Player(saved["calls"], saved["vectors"])
    error, failed = _play(suite, case, player, saved["recorded_at"])
    if error:
        failed = [error]
    if player.missing:
        failed = ["ran out of recorded answers", *failed]
    elif player.unused():
        failed = [f"{player.unused()} recorded answers not used", *failed]
    return player, failed


# --- recording -------------------------------------------------------------------

def _path(folder: Path, suite: str, case: dict) -> Path:
    return Path(folder) / suite / f"{case['id']}.json"


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _save(path: Path, data: dict) -> None:
    """Whole or not at all: a stopped recording must not look finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    os.replace(part, path)


def record_suite(suite: str, cases: list[dict], client: Any, folder: Path, *,
                 stale: bool = False, again: bool = False, max_calls: int | None = None,
                 delay: float | None = None, echo: Callable[[str], None] = print) -> None:
    """Record the cases with no recording; with `stale` also those whose prompt
    or case changed since, with `again` all of them. `client` may be a function
    that makes one: each case runs in its own event loop, and a real client's
    open connections belong to the loop that made them."""
    def needed(case: dict) -> bool:
        saved = _load(_path(folder, suite, case))
        if saved is None or again:
            return True
        return stale and _stale(case, saved)

    cases = [case for case in cases if needed(case)]
    budget, delay = Budget(max_calls), SUITES[suite].delay if delay is None else delay
    for number, case in enumerate(cases, 1):
        if not budget.allows():
            echo(f"Stopped: the budget of {max_calls} calls is spent.")
            break
        if number > 1 and delay:
            time.sleep(delay)
        left = None if max_calls is None else max_calls - budget.used
        recorder = replay.Recorder(client() if callable(client) else client, left)
        moment = int(time.time())
        error, failed = _play(suite, case, recorder, moment)
        budget.spend(recorder.asked)
        if any(is_quota_error(e) for e in [error, *recorder.errors]):
            echo(f"Stopped at {case['id']}: Gemini quota used up (429). Run it again later.")
            break
        if any(e.startswith(replay.OverBudget.__name__) for e in recorder.errors):
            echo(f"Stopped at {case['id']}, not recorded: the budget of {max_calls} calls is spent.")
            break
        error = error or "".join(recorder.errors[:1])
        if error:
            echo(f"[{number}/{len(cases)}] {case['id']}: not recorded, {error[:120]}")
            continue
        saved = json.loads(json.dumps({
            "case": case, "model": MODEL, "recorded_at": moment, "passed": not failed,
            "prompts": _prompts_used(recorder.prompts),
            "calls": recorder.calls, "vectors": recorder.vectors}))
        player, replayed = _replay(suite, case, saved)
        if player.changed_call or replayed != failed:
            echo(f"[{number}/{len(cases)}] {case['id']}: not recorded, its replay differs "
                 f"(call {player.changed_call}): {replayed} instead of {failed}")
            continue
        _save(_path(folder, suite, case), saved)
        echo(f"[{number}/{len(cases)}] {case['id']}: "
             + ("ok" if not failed else "MISS " + " ".join(failed)))
    echo(f"Calls: {budget.used}")


# --- document search ----------------------------------------------------------------
# One recording for all questions: vectors in documents.npz, the rest beside it.

class _PassageMissing(BaseException):
    """Not an Exception: the indexing worker would retry it."""


def _questions_passed(cases: dict, embed: Callable) -> dict[str, bool]:
    found = evaluate_documents.found(cases, embed)
    passed = {case["question"]: evaluate_documents.expected(cases, case["quote"])
              in found[case["question"]][:5] for case in cases["answerable"]}
    return passed | {question: not found[question] for question in cases["unanswerable"]}


def record_documents(cases: dict, client: Any, folder: Path, *, max_calls: int | None = None,
                     delay: float = 0.7, echo: Callable[[str], None] = print) -> None:
    recorder, budget = replay.Recorder(client), Budget(max_calls)
    try:
        with _settings():
            passed = _questions_passed(
                cases, evaluate_documents.embedder(recorder, budget, delay))
    except SystemExit as stopped:
        echo(f"{stopped} Nothing was saved.")
        return
    if recorder.errors:  # search hid it and used keywords alone
        echo(f"An embedding failed: {recorder.errors[0][:120]}. Nothing was saved.")
        return
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    vectors = np.array(list(recorder.vectors.values()), dtype=np.float32)
    with open(folder / "documents.part", "wb") as part:
        np.savez_compressed(part, vectors=vectors)
    os.replace(folder / "documents.part", folder / "documents.npz")
    _save(folder / "documents.json", {
        "model": _SETTINGS["GEMINI_EMBEDDING_MODEL"], "recorded_at": int(time.time()),
        "passed": passed, "keys": list(recorder.vectors)})
    echo(f"{sum(passed.values())} of {len(passed)} questions pass. Calls: {budget.used}")


def run_documents(folder: Path, cases: dict | None = None) -> list[Result]:
    cases = cases or evaluate_documents.load_cases()
    questions = [case["question"] for case in cases["answerable"]] + cases["unanswerable"]
    saved = _load(Path(folder) / "documents.json")
    if saved is None:
        return [Result(question, None, False, reason="not recorded") for question in questions]
    with np.load(Path(folder) / "documents.npz") as stored:
        player = replay.Player([], dict(zip(saved["keys"], stored["vectors"].tolist())))
    unknown: set[str] = set()

    def embed(text: str, task_type: str) -> list[float]:
        try:
            return embed_text(player, text, task_type=task_type)
        except replay.NoRecording:
            if task_type == DOCUMENT_TASK_TYPE:
                raise _PassageMissing from None
            unknown.add(text)
            raise

    try:
        with _settings():
            now = _questions_passed(cases, embed)
    except _PassageMissing:
        return [Result(question, saved["passed"].get(question), False, True,
                       "a document changed since the recording") for question in questions]
    return [Result(question, None if question in unknown else saved["passed"].get(question),
                   now[question], reason="" if now[question] else "wrong passages found")
            for question in questions]


# --- replaying and reporting -------------------------------------------------------

def _result(suite: str, folder: Path, case: dict) -> Result:
    saved = _load(_path(folder, suite, case))
    if saved is None:
        return Result(case["id"], None, False, reason="not recorded")
    player, failed = _replay(suite, case, saved)
    return Result(case["id"], saved["passed"], not failed,
                  _stale(case, saved), "; ".join(failed))


def run_suite(suite: str, folder: Path, cases: list[dict] | None = None,
              jobs: int = 1) -> list[Result]:
    """In case order. A replay changes process-wide settings and stops the
    clock, so cases run side by side only in separate processes."""
    cases = SUITES[suite].load() if cases is None else cases
    one = partial(_result, suite, Path(folder))
    if min(jobs, len(cases)) < 2 or not any(_path(folder, suite, case).exists() for case in cases):
        return [one(case) for case in cases]
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        return list(pool.map(one, cases, chunksize=4))


def _run(name: str) -> list[Result]:
    return run_documents(RECORDINGS) if name == DOCUMENTS else run_suite(
        name, RECORDINGS, jobs=min(8, os.cpu_count() or 1))


def scorecard(results_by_suite: dict[str, list[Result]]) -> str:
    """Markdown, for the terminal and the CI run's page."""
    lines = ["## Offline evals", "", "| Suite | Passed | Notes |", "|---|---|---|"]
    lists: dict[str, list[str]] = {"Regressions": [], "Known misses": [], "Not recorded": []}
    for suite, results in results_by_suite.items():
        played = [r for r in results if r.was is not None]
        worse = regressions(results)
        stale = [r for r in played if r.stale]
        fixed = [r for r in played if r.now and not r.was and not r.stale]
        notes = [f"{len(found)} {name}" for name, found in (
            ("regressions", worse), ("stale", stale), ("now pass", fixed)) if found]
        lines.append(f"| {suite} | {sum(r.now for r in played)} of {len(played)} | "
                     f"{', '.join(notes) or 'none'} |")
        lists["Regressions"] += [f"{suite}/{r.id}: {r.reason}" for r in worse]
        lists["Known misses"] += [f"{suite}/{r.id}: {r.reason}" for r in played
                                  if not r.now and not r.was]
        lists["Not recorded"] += [f"{suite}/{r.id}" for r in results if r.was is None]
    for title, items in lists.items():
        if title == "Not recorded" and len(items) > 10:
            lines += ["", f"**Not recorded:** {len(items)} cases"]
        elif items:
            lines += ["", f"**{title}**", "", *(f"- {item}" for item in items)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runs = commands.add_parser("run", help="replay the recordings (no API call)")
    runs.add_argument("--suite", choices=NAMES)
    records = commands.add_parser("record", help="record from live Gemini")
    records.add_argument("--suite", choices=NAMES, required=True)
    records.add_argument("--core", action="store_true")
    records.add_argument("--only", help="record these again: id prefixes, comma separated")
    records.add_argument("--stale", action="store_true")
    records.add_argument("--max-calls", type=int)
    args = parser.parse_args(argv)
    if args.command == "run":
        results = {name: _run(name) for name in ([args.suite] if args.suite else NAMES)}
        print(scorecard(results))
        worse = [f"{name}/{r.id}" for name, found in results.items() for r in regressions(found)]
        eval_ledger.add_replay({name: {
            "passed": f"{sum(r.now for r in found if r.was is not None)}"
                      f"/{sum(r.was is not None for r in found)}",
            "stale": sum(r.stale for r in found if r.was is not None)}
            for name, found in results.items()}, worse)
        return int(bool(worse))
    from dotenv import load_dotenv
    from google import genai

    load_dotenv(ROOT / ".env")
    connect = partial(genai.Client, api_key=os.environ["GEMINI_API_KEY"],
                      http_options=genai.types.HttpOptions(timeout=60_000))
    if args.suite == DOCUMENTS:
        record_documents(evaluate_documents.load_cases(), connect(), RECORDINGS,
                         max_calls=args.max_calls)
        return 0
    record_suite(args.suite, pick(SUITES[args.suite].load(), core=args.core, only=args.only),
                 connect, RECORDINGS, stale=args.stale, again=bool(args.only),
                 max_calls=args.max_calls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
