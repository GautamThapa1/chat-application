"""Evaluate whole agent turns (router, specialists, tools) on labelled cases.

    uv run python scripts/evaluate_agents.py run --label baseline --only notes-
    uv run python scripts/evaluate_agents.py run --label baseline
    uv run python scripts/evaluate_agents.py run --core --repeats 1 --max-calls 40 --label x
    uv run python scripts/evaluate_agents.py compare eval_results/agents/<before> <after>
    uv run python scripts/evaluate_agents.py report eval_results/agents/<run>
    uv run python scripts/evaluate_agents.py history

`run` calls live Gemini (GEMINI_API_KEY, read from .env) for every model call
of a turn, and runs the real tools against a temporary database: each case run
gets a new user with the case's `setup` data, so nothing touches real data.
Avoid cases that reach web search: they would spend Tavily quota.

Free tier: a turn makes about 2 model calls, and the daily quota is small.
`--core --repeats 1` runs the marked cases once (about 25 calls); `--max-calls`
caps a run; a 429 stops the run and that case is not scored (see eval_budget.py).

A case run passes when every check in its `expect` holds (see CHECKS). Runs
are saved under eval_results/agents/ (git-ignored).
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import secrets
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.chat import db, llm_data  # noqa: E402,F401 (llm_data registers the checkpoint saver)
from backend.chat.checkpoint_store import agent_saver  # noqa: E402
from backend.orchestrator import proposals as card_answers  # noqa: E402
from backend.orchestrator import record_logic, records_client  # noqa: E402
from backend.orchestrator.grpc_session import Identity  # noqa: E402
from backend.orchestrator.llm_ports import RecordsAdapter, RemoteData, turn_identity  # noqa: E402
from backend.chat import db as _chat_db  # noqa: E402
from backend.orchestrator.turns import time_context as _zone_time_context  # noqa: E402


class _LocalCards:
    """Card answers over this process's chat database (graph state, markers)."""

    def saver(self, who):
        return agent_saver()

    def marker(self, who, conversation_id):
        return _chat_db.turn_marker(who.user_id, conversation_id)

    def clear_marker(self, who, conversation_id, request_id):
        _chat_db.clear_turn_marker(who.user_id, conversation_id, request_id)


class _ScriptData:
    """The library's data port as a turn in the web app gets it: notes,
    memories and tasks in records (RemoteData), the rest in chat's tables."""

    def __init__(self, records_stub) -> None:
        self._records = records_stub

    def __getattr__(self, method: str):
        from backend.chat import data_rpc
        from backend.llm import ports

        if method in data_rpc.METHODS:
            return lambda user_id, *a, **k: getattr(data_rpc._adapter, method)(user_id, *a, **k)
        if method.startswith("_") or not hasattr(ports.ChatData, method):
            raise AttributeError(method)
        return lambda user_id, *a, **k: getattr(_remote(user_id), method)(user_id, *a, **k)


_records_stub = None


def _metadata(user_id: int) -> tuple:
    from backend.orchestrator.grpc_session import internal_metadata

    who = _who(user_id)
    return internal_metadata(who.user_id, who.timezone)


def _remote(user_id: int):
    return RemoteData(None, _who(user_id), records=_records_stub)


def _wire_records() -> None:
    """Records as the web app reaches it: a local records service
    (RECORDS_TARGET). Kept as it is when already set up (tests)."""
    import grpc

    from backend.generated import records_pb2_grpc
    from backend.llm import ports

    global _records_stub
    try:
        records_client.client()
    except RuntimeError:
        channel = grpc.insecure_channel(
            os.getenv("RECORDS_TARGET", records_client.DEFAULT_TARGET))
        _records_stub = records_pb2_grpc.RecordsServiceStub(channel)
        records_client.use(records_client.RecordsClient(_records_stub))
        ports.set_default_records(RecordsAdapter())
        ports.set_default(_ScriptData(_records_stub))
        card_answers.use(_LocalCards())
    else:
        _records_stub = records_client.client()._stub


def _who(user_id: int) -> Identity:
    return Identity(user_id=user_id, timezone=_chat_db.get_user_timezone(user_id))


def _time_context(user_id: int) -> str:
    """Today's date line for the user's prompt, as the orchestrator writes it."""
    return _zone_time_context(_chat_db.get_user_timezone(user_id))
from backend.chat.grpc_test_support import make_user  # noqa: E402
from backend.llm import proposals  # noqa: E402
from backend.llm.fake_async import as_async_client  # noqa: E402
from backend.llm.runner import run_turn_async  # noqa: E402
from backend.llm.tools import ALL_TOOL_NAMES  # noqa: E402
from backend.llm.gemini_chat import WRITE_TOOLS  # noqa: E402
from backend.llm.journal_tools import today_for  # noqa: E402
from backend.llm.tracker_tools import _source_hash  # noqa: E402
from backend.records.units import to_x100  # noqa: E402
from backend.llm.turn_control import TurnControl  # noqa: E402
from scripts import eval_documents_port, eval_ledger  # noqa: E402
from scripts.eval_budget import (  # noqa: E402
    Budget, is_quota_error, news_on_for, pick, print_compare,
)
from scripts.evaluate_web_search import (  # noqa: E402
    _isolated_app, _redact, _write_csv, read_csv,
)

CASES_PATH = Path(__file__).with_name("agent_cases.json")
RESULTS_DIR = ROOT / "eval_results" / "agents"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FINGERPRINT_FILES = (
    "backend/llm/graph/supervisor.py",
    *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "backend/llm/prompts").rglob("*.txt")),
)
# Checks, in the order failures are reported.
CHECKS = (
    "tools",           # each of these tools was called
    "no_tools",        # none of these was called
    "no_writes",       # no tool that changes data was called
    "tool_counts",     # {"tool": exact number of calls}
    "notes", "tasks", "memories",  # how many exist after the turn
    "journal_drafts",  # how many journal drafts are pending after the turn
    "tracker_drafts",  # pending tracker drafts: [[category, [[unit, amount], ...]], ...]
    "book_drafts",     # pending book cards: [[action, title, rating], ...]
    "reply_has",       # words the reply contains (case ignored)
    "reply_lacks",     # words it must not contain (case ignored)
    "asks",            # the reply asks a question
)
_TOOL_CHECKS = ("tools", "no_tools")
HISTORY_FIELDS = ("run", "label", "model", "commit", "code", "cases", "repeats", "exact",
                  "cases_all_ok", "unstable", "failed", "avg_calls", "avg_seconds")


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    cases = json.loads(Path(path).read_text())
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Case ids must be unique.")
    for case in cases:
        unknown = set(case["expect"]) - set(CHECKS)
        if unknown:
            raise ValueError(f"{case['id']}: unknown checks {sorted(unknown)}.")
        named = [*(t for key in _TOOL_CHECKS for t in case["expect"].get(key, [])),
                 *case["expect"].get("tool_counts", {})]
        bad = sorted(set(named) - set(ALL_TOOL_NAMES))
        if bad:
            raise ValueError(f"{case['id']}: unknown tools {bad}.")
    return cases


# --- scoring -----------------------------------------------------------------

def _drafts_key(drafts) -> list:
    return sorted((category, sorted((unit, float(amount)) for unit, amount in amounts))
                  for category, amounts in drafts)


def failed_checks(expect: dict, record: dict) -> list[str]:
    """The names of the checks a case run failed, in CHECKS order."""
    if record["error"]:
        return ["error"]
    tools, reply, after = record["tools"], record["reply"].casefold(), record["after"]
    failed = []
    failed += [f"tools:{t}" for t in expect.get("tools", []) if t not in tools]
    failed += [f"no_tools:{t}" for t in expect.get("no_tools", []) if t in tools]
    writes = [t for t in tools if t in WRITE_TOOLS]
    if expect.get("no_writes") and writes:
        failed.append("no_writes:" + ",".join(writes))
    counts = Counter(tools)
    failed += [f"tool_counts:{t}" for t, n in expect.get("tool_counts", {}).items()
               if counts[t] != n]
    failed += [name for name in ("notes", "tasks", "memories", "journal_drafts")
               if name in expect and after[name] != expect[name]]
    if "tracker_drafts" in expect and (
            _drafts_key(after["tracker_drafts"]) != _drafts_key(expect["tracker_drafts"])):
        failed.append("tracker_drafts")
    if "book_drafts" in expect and (
            sorted(map(tuple, after["book_drafts"])) != sorted(map(tuple, expect["book_drafts"]))):
        failed.append("book_drafts")
    failed += [f"reply_has:{w}" for w in expect.get("reply_has", []) if w.casefold() not in reply]
    failed += [f"reply_lacks:{w}" for w in expect.get("reply_lacks", []) if w.casefold() in reply]
    if expect.get("asks") and "?" not in reply:
        failed.append("asks")
    return failed


# --- running -----------------------------------------------------------------

class _Counting:
    """client.aio that counts model calls."""

    def __init__(self, aio):
        self._aio, self.calls = aio, 0
        self.models = self

    async def generate_content_stream(self, **kwargs):
        self.calls += 1
        return await self._aio.models.generate_content_stream(**kwargs)

    async def count_tokens(self, **kwargs):
        return await self._aio.models.count_tokens(**kwargs)


def _day(user_id: int, days_ago: int) -> str:
    return (today_for(user_id) - timedelta(days=days_ago)).isoformat()


def _tracker_fields(user_id: int, item: dict) -> dict:
    return {"category": item["category"], "event_date": _day(user_id, item.get("days_ago", 0)),
            "note": item.get("note", ""),
            "amounts": [{"unit": unit, "amount_x100": to_x100(amount)}
                        for unit, amount in item["amounts"]]}


def _seed(user_id: int, chat: int, setup: dict) -> None:
    seed = lambda: f"seed:{secrets.token_hex(8)}"  # noqa: E731
    for title, content in setup.get("notes", []):
        _remote(user_id).save_note_idempotent(user_id, title, content, seed())
    for title, content in setup.get("memories", []):
        _remote(user_id).save_memory_idempotent(user_id, title, content, seed())
    for title, due in setup.get("tasks", []):
        _remote(user_id).create_task_idempotent(user_id, title, due, seed())
    for item in setup.get("journal", []):
        records_client.client().journal_create(user_id, record_logic.validate_journal({
            "title": item["title"], "content": item["content"],
            "event_date": _day(user_id, item.get("days_ago", 0)),
            "category": item.get("category", "personal"), "tags": []}),
            f"seed:{secrets.token_hex(8)}")
    for item in setup.get("books", []):
        records_client.client().book_create(user_id, {
            "title": item["title"], "author": item.get("author", ""),
            "finished_on": _day(user_id, item.get("days_ago", 0)),
            "rating": item.get("rating", 0)}, seed())
    eval_documents_port.use(setup.get("documents", []))
    news = setup.get("news", [])
    if news:  # shared public articles: written by the web app's token, no user
        from backend.generated import records_pb2
        from backend.orchestrator.grpc_session import internal_metadata

        _records_stub.UpsertNewsArticles(records_pb2.UpsertNewsArticlesRequest(articles=[
            records_pb2.NewsArticleIn(
                source=item.get("source", "Release notes from fastapi"), url=item["url"],
                title=item["title"], text=item["text"],
                published_at=int(time.time()) - item.get("days_ago", 1) * 86400)
            for item in news]), metadata=internal_metadata(), timeout=30)
    for item in setup.get("tracker_records", []):
        record_logic.apply(user_id, chat, proposals.new(
            "tracker", "create", _tracker_fields(user_id, item)), None)
    pending = [proposals.new("tracker", "create", _tracker_fields(user_id, item),
                             source_hash=_source_hash(item.get("message", "")))
               for item in setup.get("tracker_drafts", [])]
    if pending:
        asyncio.run(card_answers.seed_pending(_who(user_id), chat, pending))


def _after(user_id: int, chat: int) -> dict:
    from backend.generated import records_pb2

    def count(kind: str) -> int:
        found = _records_stub.ListItems(records_pb2.ListItemsRequest(kind=kind, limit=1),
                                        metadata=_metadata(user_id), timeout=30)
        return found.total_count
    cards = asyncio.run(card_answers.list_pending(_who(user_id), chat))
    return {
        "notes": count("note"), "memories": count("memory"),
        "tasks": len(_remote(user_id).get_tasks(user_id)),
        "journal_drafts": sum(card["type"] == "journal" for card in cards),
        "tracker_drafts": [[c["fields"]["category"],
                            [[a["unit"], a["amount_x100"] / 100] for a in c["fields"]["amounts"]]]
                           for c in cards if c["type"] == "tracker"],
        "book_drafts": [[c["action"], c["fields"]["title"], c["fields"]["rating"]]
                        for c in cards if c["type"] == "book"],
    }


async def run_case(case: dict, client, aio, model: str, user_id: int) -> dict:
    """One whole turn of a case, on a fresh user's data, as that user."""
    with turn_identity(await asyncio.to_thread(_who, user_id)):
        return await _run_case(case, client, aio, model, user_id)


async def _run_case(case: dict, client, aio, model: str, user_id: int) -> dict:
    record = {"id": case["id"], "tools": [], "reply": "", "error": "", "calls": 0,
              "seconds": 0.0, "after": {}}
    chat = (await asyncio.to_thread(db.create_conversation, user_id, case["id"]))["id"]
    await asyncio.to_thread(_seed, user_id, chat, case.get("setup", {}))
    history = case.get("history", [])
    for user_text, reply in zip(history[::2], history[1::2]):
        await asyncio.to_thread(db.save_conversation, user_id, chat, user_text["content"],
                                reply["content"], secrets.token_hex(8))
    anchor = max([0, *(m["id"] for m in db.get_conversation_messages(user_id, chat))])
    control = TurnControl(conversation_id=chat, can_confirm=True, turn_anchor=anchor,
                          time_context=await asyncio.to_thread(_time_context, user_id))
    counting = _Counting(aio)
    reply = []
    started = time.monotonic()
    try:
        async for kind, *payload in run_turn_async(
                case["message"], client, counting, model, history, user_id,
                secrets.token_hex(8), control=control):
            if kind in ("chunk", "final"):
                reply.append(payload[0])
            elif kind == "tool_result":
                record["tools"].append(payload[0])
    except Exception as exc:  # one failed case must not lose the run
        record["error"] = _redact(f"{type(exc).__name__}: {exc}")[:300]
    record["reply"] = "".join(reply)
    record["calls"] = counting.calls
    record["seconds"] = round(time.monotonic() - started, 1)
    record["after"] = await asyncio.to_thread(_after, user_id, chat)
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


def run(cases, client, model, results_dir=RESULTS_DIR, label="", repeats=2, delay=12.0,
        aio=None, echo=lambda line: None, max_calls=None) -> Path:
    """Run each case `repeats` times, saving as it goes; return the run's folder."""
    aio = aio or getattr(client, "aio", None) or as_async_client(client)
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

    async def run_all():
        total, done = len(cases) * repeats, 0
        for case in cases:
            for repeat in range(repeats):
                if not budget.allows():
                    echo(f"Stopped: the budget of {max_calls} model calls is spent.")
                    return "budget"
                if done and delay:
                    await asyncio.sleep(delay)  # free-tier rate limits
                user_id = await asyncio.to_thread(
                    make_user, f"eval_{done}_{secrets.token_hex(3)}",
                    secrets.token_hex(12))
                record = await run_case(case, client, aio, model, user_id)
                budget.spend(record["calls"])
                if is_quota_error(record["error"]):
                    echo(f"Stopped at {case['id']}: Gemini quota used up (429). "
                         f"{done} runs kept; run the rest after the quota resets.")
                    return "quota"
                record["repeat"] = repeat
                record["failed"] = failed_checks(case["expect"], record)
                done += 1
                with open(run_dir / "records.jsonl", "a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                mark = "ok" if not record["failed"] else "MISS " + " ".join(record["failed"])
                echo(f"[{done}/{total}] {case['id']}: {mark} "
                     f"({record['calls']} calls, {record['seconds']}s)")

    try:
        with _isolated_app():
            _wire_records()  # seed the databases the turns read (this file may be loaded twice)
            stopped = asyncio.run(run_all())
    finally:
        eval_documents_port.use([])
    if stopped:
        (run_dir / "meta.json").write_text(json.dumps(meta | {"stopped": stopped}, indent=1))
    echo(f"Model calls: {budget.used}")
    report(run_dir)
    return run_dir


def report(run_dir: Path) -> dict:
    """Total a run, write its misses, and update history.csv."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    cases = {c["id"]: c for c in json.loads((run_dir / "cases.json").read_text())}
    records = [r for r in read_records(run_dir) if r["id"] in cases]
    by_case: dict[str, list[dict]] = {}
    for record in records:
        by_case.setdefault(record["id"], []).append(record)
    per_case = {case_id: {"ok": sum(not r["failed"] for r in runs), "runs": len(runs)}
                for case_id, runs in by_case.items()}
    checks = Counter(name.split(":")[0] for r in records for name in r["failed"])
    _write_csv(run_dir / "misses.csv", ("id", "repeat", "failed", "tools", "reply"), [
        {"id": r["id"], "repeat": r["repeat"], "failed": " ".join(r["failed"]),
         "tools": ",".join(r["tools"]), "reply": " ".join(r["reply"].split())[:300]}
        for r in records if r["failed"]])
    total = len(records)
    totals = meta | {
        "run": run_dir.name,
        "cases": len(by_case),
        "exact": f"{sum(c['ok'] for c in per_case.values())}/{total}",
        "cases_all_ok": f"{sum(c['ok'] == c['runs'] for c in per_case.values())}/{len(by_case)}",
        "unstable": sum(0 < c["ok"] < c["runs"] for c in per_case.values()),
        "failed": sum(bool(r["error"]) for r in records),
        "avg_calls": round(sum(r["calls"] for r in records) / total, 1) if total else 0,
        "avg_seconds": round(sum(r["seconds"] for r in records) / total, 1) if total else 0,
    }
    (run_dir / "scores.json").write_text(json.dumps(
        {"totals": totals, "checks": dict(checks), "cases": per_case},
        indent=1, ensure_ascii=False))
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
            print(f"  {row['id']} #{row['repeat']}: {row['failed']} | tools={row['tools']}"
                  f" | {row['reply'][:120]}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run", help="run the cases (live Gemini)")
    running.add_argument("--label", default="", help="what changed in this iteration")
    running.add_argument("--repeats", type=int, default=2, help="runs per case")
    running.add_argument("--only", help="comma-separated ids or id prefixes")
    running.add_argument("--core", action="store_true", help="only the cases marked core")
    running.add_argument("--max-calls", type=int, help="stop after this many model calls")
    running.add_argument("--delay", type=float, default=12.0, help="seconds between turns")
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
    import os
    cases = pick(load_cases(), core=args.core, only=args.only)
    print(f"{len(cases)} cases x {args.repeats} = {len(cases) * args.repeats} turns, "
          f"about {len(cases) * args.repeats * 2} model calls", flush=True)
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    try:
        with genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                          http_options=build_http_options()) as client:
            run_dir = run(cases, client, model, label=args.label, repeats=args.repeats,
                          delay=args.delay, echo=print, max_calls=args.max_calls)
        _print_totals(report(run_dir), run_dir)
    finally:  # a run that crashed is recorded too, as unfinished
        eval_ledger.sync()


if __name__ == "__main__":
    main()
