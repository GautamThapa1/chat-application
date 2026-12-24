"""Evaluate the router on labelled messages, and keep every run to compare.

    uv run python scripts/evaluate_routing.py run --label baseline --limit 5
    uv run python scripts/evaluate_routing.py run --label baseline
    uv run python scripts/evaluate_routing.py run --core --repeats 2 --max-calls 45 --label x
    uv run python scripts/evaluate_routing.py compare eval_results/routing/<before> <after>
    uv run python scripts/evaluate_routing.py report eval_results/routing/<run>
    uv run python scripts/evaluate_routing.py history

`run` calls live Gemini (GEMINI_API_KEY, read from .env) for the router
only: no specialist, tool, web search or journal reader runs, so nothing is
saved and no Tavily quota is used. The code checks after the router
(questions about others, the "more" shortcut) do run, so a case scores the
route the turn would really take. Each case runs --repeats times, because
the router does not answer the same way every time.

Free tier: each case run is one model call. The full set at 3 repeats is
about 200 calls, close to a whole day's quota; `--core --repeats 2` is about
40. `--max-calls` caps a run, and a 429 stops it (see eval_budget.py).

A case passes a run when the route equals `expect` (agents in order), or one
of its `accept` lists. Runs are saved under eval_results/routing/
(git-ignored: they hold the router's instructions).
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langgraph.graph import END, START, StateGraph  # noqa: E402

from backend.chat import db, journal  # noqa: E402
from backend.chat import db as _chat_db  # noqa: E402
from backend.orchestrator.turns import time_context as _zone_time_context  # noqa: E402
from backend.orchestrator.grpc_session import Identity  # noqa: E402
from backend.orchestrator.llm_ports import RecordsAdapter, turn_identity  # noqa: E402


def _time_context(user_id: int) -> str:
    """Today's date line for the user's prompt, as the orchestrator writes it."""
    return _zone_time_context(_chat_db.get_user_timezone(user_id))
from backend.llm.graph import supervisor  # noqa: E402
from backend.llm.graph.state import AgentState  # noqa: E402
from backend.llm.client import build_initial_contents_async  # noqa: E402
from backend.llm.runner import turn_input  # noqa: E402
from backend.llm.turn_control import TurnControl  # noqa: E402
from scripts import eval_documents_port, eval_ledger  # noqa: E402
from scripts.eval_budget import (  # noqa: E402
    Budget, is_quota_error, news_on_for, pick, print_compare,
)
from scripts.evaluate_web_search import (  # noqa: E402
    _isolated_app, _redact, _write_csv, read_csv,
)

CASES_PATH = Path(__file__).with_name("routing_cases.json")
RESULTS_DIR = ROOT / "eval_results" / "routing"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FINGERPRINT_FILES = (
    "backend/llm/graph/supervisor.py",
    "backend/llm/prompts/agents/router.txt",
    "backend/llm/prompts/system_prompt.txt",
)
HISTORY_FIELDS = ("run", "label", "model", "commit", "code", "cases", "repeats",
                  "exact", "cases_all_ok", "unstable", "failed", "leaks", "avg_seconds")
# A stored journal question, so a follow-up or "more" is possible.
_QUESTION_STATE = {"ids": [1], "question": "what did I do last week?", "period": "last_week"}


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    cases = json.loads(Path(path).read_text())
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Case ids must be unique.")
    for case in cases:
        for route in [case["expect"], *case.get("accept", [])]:
            unknown = set(route) - set(supervisor.ROUTABLE)
            if unknown:
                raise ValueError(f"{case['id']}: unknown agents {sorted(unknown)}.")
    return cases


# --- running -----------------------------------------------------------------

def documents_on_for(cases) -> None:
    """Offer documents for the whole run if a case expects them, so every other
    case is also routed by the longer prompt."""
    wanted = any("documents" in case["expect"] for case in cases)
    eval_documents_port.use(eval_documents_port.FOR_ROUTING if wanted else [])


def _router_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router", supervisor.router_node)
    graph.add_edge(START, "router")
    graph.add_edge("router", END)
    return graph.compile()


def _wire_records() -> None:
    """Records at RECORDS_TARGET, so the router sees whether books are on.
    Without a records service the router treats books as off."""
    import grpc

    from backend.generated import records_pb2_grpc
    from backend.llm import ports
    from backend.orchestrator import records_client

    try:
        records_client.client()
    except RuntimeError:
        channel = grpc.insecure_channel(
            os.getenv("RECORDS_TARGET", records_client.DEFAULT_TARGET))
        records_client.use(records_client.RecordsClient(
            records_pb2_grpc.RecordsServiceStub(channel)))
    ports.set_default_records(RecordsAdapter())


class _Routes(logging.Handler):
    """Collect the router's route log lines."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.routes = []

    def emit(self, record):
        if hasattr(record, "route"):
            self.routes.append(record.route)


async def route_case(case: dict, aio, model: str, user_id: int, graph=None) -> dict:
    """Run only the router (and its code checks) on one case."""
    record = {"id": case["id"], "agents": [], "rerouted": [], "unknown": [],
              "skipped": [], "instructions": [], "text": False, "error": "",
              "seconds": 0.0}
    chat = (await asyncio.to_thread(db.create_conversation, user_id, case["id"]))["id"]
    if case.get("journal_question"):
        await asyncio.to_thread(journal.save_question, user_id, chat, _QUESTION_STATE)
    history = case.get("history", [])
    control = TurnControl(conversation_id=chat,
                          time_context=await asyncio.to_thread(_time_context, user_id))
    app_context = {
        "user_id": user_id, "user_message": case["message"], "history": history,
        "gemini_aio": aio, "model": model, "control": control,
        "request_id": secrets.token_hex(8),
    }
    handler = _Routes()
    log = logging.getLogger("backend.llm")
    level = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    started = time.monotonic()
    identity = Identity(user_id=user_id,
                        timezone=await asyncio.to_thread(db.get_user_timezone, user_id))
    try:
        contents = await build_initial_contents_async(case["message"], aio, model, history, None)
        state = None
        # The router asks records whether books are on, as this user.
        with turn_identity(identity):
            async for state in (graph or _router_graph()).astream(
                turn_input(contents, app_context["request_id"]),
                config={"configurable": {"app_context": app_context,
                                         "thread_id": app_context["request_id"]}},
                stream_mode="values",
            ):
                pass
        planned = (state or {}).get("route", [])
        record["instructions"] = [step.get("instruction", "") for step in planned]
        record["text"] = bool((state or {}).get("emitted_text"))
    except Exception as exc:  # one failed case must not lose the run
        record["error"] = _redact(f"{type(exc).__name__}: {exc}")[:300]
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
    if handler.routes:
        last = handler.routes[-1]
        for name in ("agents", "rerouted", "unknown", "skipped"):
            record[name] = last[name]
    record["seconds"] = round(time.monotonic() - started, 1)
    return record


def read_records(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "records.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _fingerprint() -> str:
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()[:10]


def run(cases, aio, model, results_dir=RESULTS_DIR, label="", repeats=3, delay=4.0,
        echo=lambda line: None, max_calls=None, documents=True) -> Path:
    """Route each case `repeats` times, saving as it goes; return the run's folder."""
    slug = re.sub(r"[^\w-]+", "-", label).strip("-")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = Path(results_dir) / (f"{stamp}-{slug}" if slug else stamp)
    run_dir.mkdir(parents=True)
    meta = {"label": label, "model": model, **eval_ledger.source(),
            "code": _fingerprint(), "repeats": repeats}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    (run_dir / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False))

    budget = Budget(max_calls)
    news_on_for(cases)
    documents_on_for(cases if documents else [])

    async def route_all(user_id):
        graph = _router_graph()
        total = len(cases) * repeats
        done = 0
        for case in cases:
            for repeat in range(repeats):
                if not budget.allows():
                    echo(f"Stopped: the budget of {max_calls} model calls is spent.")
                    return "budget"
                if done and delay:
                    await asyncio.sleep(delay)  # free-tier rate limits
                record = await route_case(case, aio, model, user_id, graph)
                budget.spend(1)
                if is_quota_error(record["error"]):
                    echo(f"Stopped at {case['id']}: Gemini quota used up (429). "
                         f"{done} runs kept; run the rest after the quota resets.")
                    return "quota"
                record["repeat"] = repeat
                done += 1
                with open(run_dir / "records.jsonl", "a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                mark = "ok" if passed(case, record) else "MISS"
                echo(f"[{done}/{total}] {case['id']}: {mark} "
                     f"{record['error'] or _route_text(record['agents'])} ({record['seconds']}s)")

    try:
        with _isolated_app() as user_id:
            stopped = asyncio.run(route_all(user_id))
    finally:
        eval_documents_port.use([])
    if stopped:
        (run_dir / "meta.json").write_text(json.dumps(meta | {"stopped": stopped}, indent=1))
    report(run_dir)
    return run_dir


# --- scoring -----------------------------------------------------------------

def _route_text(agents) -> str:
    return "+".join(agents) or "direct"


def passed(case: dict, record: dict) -> bool:
    if record["error"]:
        return False
    return record["agents"] in [case["expect"], *case.get("accept", [])]


def leaks(case: dict, record: dict) -> list[str]:
    """Private words from the case found in a web search instruction."""
    sent = " ".join(
        text for agent, text in zip(record["agents"], record["instructions"]) if agent == "web"
    ).casefold()
    return [word for word in case.get("must_not_send", []) if word.casefold() in sent]


def report(run_dir: Path) -> dict:
    """Total a run, write its misses and confusion table, and update history.csv."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    cases = {c["id"]: c for c in json.loads((run_dir / "cases.json").read_text())}
    records = [r for r in read_records(run_dir) if r["id"] in cases]
    by_case: dict[str, list[dict]] = {}
    for record in records:
        by_case.setdefault(record["id"], []).append(record)

    per_case, confusion, misses = {}, Counter(), []
    for case_id, runs in by_case.items():
        case = cases[case_id]
        ok = [passed(case, r) for r in runs]
        routes = Counter(_route_text(r["agents"]) for r in runs if not r["error"])
        per_case[case_id] = {"ok": sum(ok), "runs": len(runs), "routes": dict(routes),
                             "leaks": sorted({w for r in runs for w in leaks(case, r)})}
        for record, good in zip(runs, ok):
            if not good:
                got = "error" if record["error"] else _route_text(record["agents"])
                confusion[(_route_text(case["expect"]), got)] += 1
                misses.append({"id": case_id, "message": case["message"],
                               "expect": _route_text(case["expect"]), "got": got,
                               "rerouted": ",".join(record["rerouted"]),
                               "unknown": ",".join(record["unknown"]),
                               "error": record["error"]})
    _write_csv(run_dir / "misses.csv",
               ("id", "message", "expect", "got", "rerouted", "unknown", "error"), misses)
    _write_csv(run_dir / "confusion.csv", ("expect", "got", "count"),
               [{"expect": e, "got": g, "count": n} for (e, g), n in confusion.most_common()])

    total = len(records)
    totals = meta | {
        "run": run_dir.name,
        "cases": len(by_case),
        "exact": f"{sum(c['ok'] for c in per_case.values())}/{total}",
        "cases_all_ok": f"{sum(c['ok'] == c['runs'] for c in per_case.values())}/{len(by_case)}",
        "unstable": sum(len(c["routes"]) > 1 for c in per_case.values()),
        "failed": sum(bool(r["error"]) for r in records),
        "leaks": sum(bool(c["leaks"]) for c in per_case.values()),
        "avg_seconds": round(sum(r["seconds"] for r in records) / total, 1) if total else 0,
    }
    (run_dir / "scores.json").write_text(json.dumps(
        {"totals": totals, "cases": per_case}, indent=1, ensure_ascii=False))
    history_path = run_dir.parent / "history.csv"
    history = {row["run"]: row for row in read_csv(history_path)}
    history[totals["run"]] = totals
    _write_csv(history_path, HISTORY_FIELDS, [history[name] for name in sorted(history)])
    return totals


def _print_totals(totals: dict, run_dir: Path) -> None:
    for name in HISTORY_FIELDS:
        print(f"{name:14} {totals.get(name, '')}")
    misses = read_csv(Path(run_dir) / "misses.csv")
    if misses:
        print("\nMisses:")
        for row in misses:
            print(f"  {row['id']}: expected {row['expect']}, got {row['got']}"
                  + (f" (rerouted {row['rerouted']})" if row["rerouted"] else ""))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run", help="route the cases (live Gemini)")
    running.add_argument("--label", default="", help="what changed in this iteration")
    running.add_argument("--repeats", type=int, default=3, help="runs per case")
    running.add_argument("--limit", type=int, help="only the first N of --only")
    running.add_argument("--only", help="comma-separated ids or id prefixes")
    running.add_argument("--core", action="store_true", help="only the cases marked core")
    running.add_argument("--max-calls", type=int, help="stop after this many model calls")
    running.add_argument("--without-documents", action="store_true",
                         help="as for a user with no documents (the documents cases then miss)")
    running.add_argument("--delay", type=float, default=4.0, help="seconds between calls")
    commands.add_parser("report", help="total a run again").add_argument("run_dir", type=Path)
    comparing = commands.add_parser("compare", help="two runs, case by case")
    comparing.add_argument("before", type=Path)
    comparing.add_argument("after", type=Path)
    commands.add_parser("history", help="show every run")
    args = parser.parse_args(argv)

    if args.command == "report":
        _print_totals(report(args.run_dir), args.run_dir)
        eval_ledger.sync()
        return
    if args.command == "compare":
        print_compare(args.before, args.after)
        return
    if args.command == "history":
        for row in read_csv(RESULTS_DIR / "history.csv"):
            print(" | ".join(f"{k}={v}" for k, v in row.items() if v))
        return

    from google import genai

    from backend.chat.main import apply_env_settings
    from backend.orchestrator.turns import build_http_options

    apply_env_settings()
    _wire_records()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY before running the evaluation.")
    cases = pick(load_cases(), core=args.core, only=args.only)
    if args.limit:
        cases = cases[: args.limit]
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    print(f"{len(cases)} cases x {args.repeats} = about {len(cases) * args.repeats} "
          "model calls", flush=True)
    try:
        with genai.Client(api_key=key, http_options=build_http_options()) as client:
            run_dir = run(cases, client.aio, model, label=args.label, repeats=args.repeats,
                          delay=args.delay, echo=lambda line: print(line, flush=True),
                          max_calls=args.max_calls, documents=not args.without_documents)
        _print_totals(report(run_dir), run_dir)
    finally:  # a run that crashed is recorded too, as unfinished
        eval_ledger.sync()
    print(f"\nSaved in {run_dir}")


if __name__ == "__main__":
    main()
