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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.chat import db, local_users  # noqa: E402
from backend.chat.grpc_test_support import make_user  # noqa: E402
from backend.llm import ports  # noqa: E402
from backend.llm.graph import book_question  # noqa: E402
from backend.orchestrator import proposals as card_answers  # noqa: E402
from backend.orchestrator import records_client  # noqa: E402
from backend.orchestrator.llm_ports import RecordsAdapter  # noqa: E402
from backend.records import store as records_store  # noqa: E402
from scripts import eval_documents_port, evaluate_agents, evaluate_routing, replay  # noqa: E402
from scripts.eval_budget import NEWS_EVAL_FEED, Budget, is_quota_error, pick  # noqa: E402
from tests.records_inprocess import InProcessStub  # noqa: E402

RECORDINGS = Path(__file__).with_name("recordings")
MODEL = "gemini-3.5-flash-lite"
# Fixed for every case, whatever the developer's .env says. An empty value also
# keeps .env from filling it in, so a replay has no key to call out with.
_SETTINGS = {
    "GEMINI_MODEL": MODEL, "GEMINI_EMBEDDING_MODEL": "gemini-embedding-001",
    "GEMINI_MAX_INPUT_TOKENS": "24000", "GEMINI_API_KEY": "", "TAVILY_API_KEY": "",
    "NEWS_FEEDS": NEWS_EVAL_FEED, "RECORDS_BOOKS_ENABLED": "1",
    "INTERNAL_SERVICE_TOKEN": "offline-evals",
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


# --- one case ------------------------------------------------------------------

@contextlib.contextmanager
def isolated(folder: Path) -> Iterator[int]:
    """Fresh chat and records databases with one user, records in this process;
    every setting and default is put back."""
    settings = _SETTINGS | {"DATABASE_KEY": secrets.token_hex(16)}
    environ = {name: os.environ.get(name) for name in settings}
    paths = db.DB_PATH, records_store.DB_PATH
    before = (records_client._client, ports._default, ports._records, ports._documents,
              card_answers._backend, evaluate_agents._records_stub)
    os.environ.update(settings)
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
        for name, value in environ.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _route(case: dict, client: Any, user_id: int) -> tuple[str, list[str]]:
    # Offered in every case, as in a live run, so each is routed by the full prompt.
    eval_documents_port.use([{"title": "Lease", "pages": ["Rent."]}])
    record = asyncio.run(evaluate_routing.route_case(case, client.aio, MODEL, user_id))
    if evaluate_routing.passed(case, record):
        return record["error"], []
    return record["error"], ["routed to " + evaluate_routing._route_text(record["agents"])]


@dataclass
class Suite:
    load: Callable[[], list[dict]]
    run: Callable[[dict, Any, int], tuple[str, list[str]]]  # (error, failed checks)
    delay: float  # seconds between live cases: 15 model calls a minute are free


SUITES = {
    "routing": Suite(evaluate_routing.load_cases, _route, 4.5),
}


def _play(suite: str, case: dict, client: Any, moment: int) -> tuple[str, list[str]]:
    with tempfile.TemporaryDirectory() as folder, replay.at(moment), \
            isolated(Path(folder)) as user_id:
        return SUITES[suite].run(case, client, user_id)


def _replay(suite: str, case: dict, saved: dict) -> tuple[replay.Player, list[str]]:
    player = replay.Player(saved["calls"], saved["vectors"])
    error, failed = _play(suite, case, player, saved["recorded_at"])
    if player.missing:
        failed = ["ran out of recorded answers", *failed]
    elif player.unused():
        failed = [f"{player.unused()} recorded answers not used", *failed]
    elif error:
        failed = [error]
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
    or case changed since, with `again` all of them."""
    def needed(case: dict) -> bool:
        saved = _load(_path(folder, suite, case))
        if saved is None or again:
            return True
        return stale and (saved["case"] != case or _replay(suite, case, saved)[0].stale)

    cases = [case for case in cases if needed(case)]
    budget, delay = Budget(max_calls), SUITES[suite].delay if delay is None else delay
    for number, case in enumerate(cases, 1):
        if not budget.allows():
            echo(f"Stopped: the budget of {max_calls} calls is spent.")
            break
        if number > 1 and delay:
            time.sleep(delay)
        recorder, moment = replay.Recorder(client), int(time.time())
        error, failed = _play(suite, case, recorder, moment)
        budget.spend(recorder.asked)
        if is_quota_error(error):
            echo(f"Stopped at {case['id']}: Gemini quota used up (429). Run it again later.")
            break
        if error:
            echo(f"[{number}/{len(cases)}] {case['id']}: not recorded, {error[:120]}")
            continue
        saved = json.loads(json.dumps({
            "case": case, "model": MODEL, "recorded_at": moment, "passed": not failed,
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


# --- replaying and reporting -------------------------------------------------------

def run_suite(suite: str, folder: Path, cases: list[dict] | None = None) -> list[Result]:
    results = []
    for case in SUITES[suite].load() if cases is None else cases:
        saved = _load(_path(folder, suite, case))
        if saved is None:
            results.append(Result(case["id"], None, False, reason="not recorded"))
            continue
        player, failed = _replay(suite, case, saved)
        results.append(Result(case["id"], saved["passed"], not failed,
                              player.stale or saved["case"] != case, "; ".join(failed)))
    return results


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
        if items:
            lines += ["", f"**{title}**", "", *(f"- {item}" for item in items)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runs = commands.add_parser("run", help="replay the recordings (no API call)")
    runs.add_argument("--suite", choices=SUITES)
    records = commands.add_parser("record", help="record from live Gemini")
    records.add_argument("--suite", choices=SUITES, required=True)
    records.add_argument("--core", action="store_true")
    records.add_argument("--only", help="record these again: id prefixes, comma separated")
    records.add_argument("--stale", action="store_true")
    records.add_argument("--max-calls", type=int)
    args = parser.parse_args(argv)
    if args.command == "run":
        results = {name: run_suite(name, RECORDINGS)
                   for name in ([args.suite] if args.suite else SUITES)}
        print(scorecard(results))
        return int(any(regressions(found) for found in results.values()))
    from dotenv import load_dotenv
    from google import genai

    load_dotenv(ROOT / ".env")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                          http_options=genai.types.HttpOptions(timeout=60_000))
    record_suite(args.suite, pick(SUITES[args.suite].load(), core=args.core, only=args.only),
                 client, RECORDINGS, stale=args.stale, again=bool(args.only),
                 max_calls=args.max_calls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
