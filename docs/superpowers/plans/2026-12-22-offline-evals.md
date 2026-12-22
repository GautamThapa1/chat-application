# Offline Evals Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score routing, whole agent turns and document search on fixed cases in CI, with no API call, and fail the build when a case that passed gets worse.

**Architecture:** Gemini's answers and embeddings are recorded once from a live run on the made-up cases we already have, and committed. A replay feeds them to the real router, graph, tools, services and search code, with the clock set to the recording's time and fresh databases, and applies the checks the live scripts already have.

**Tech Stack:** Python 3.12, google-genai types, NumPy, in-memory Qdrant, `time-machine` (new dev dependency), pytest, GitHub Actions.

**Spec:** none; the "Decisions" section below is the authority.

## What exists and what is missing

| Suite | Fixed cases | Live run | Offline today |
|---|---|---|---|
| Routing | 97 | `evaluate_routing.py` | `report` re-totals a saved run |
| Agent turns | 53 | `evaluate_agents.py` | the same |
| Document search | 26 answerable, 14 not | `evaluate_documents.py` | `report` tries other cut-offs on saved scores |
| Web search | yes | `evaluate_web_search.py` | graded by hand |

Saved runs hold outcomes, not Gemini's raw answers or vectors, so they cannot be replayed. They are also git-ignored, so CI has nothing to check.

## Decisions

1. **What a replay can tell.** It catches regressions in our code: route corrections, tools, cards, citations, fixed sentences, search and cut-offs. It cannot judge a new prompt or model, because the recorded answers came from the old one. Live runs stay for that.
2. **Stale recordings.** Each recorded call keeps a hash of its request (prompt, tools, contents). If the request is different now, the case still runs and is marked `stale`. Stale cases do not fail CI; the scorecard counts them, and `record --stale` renews only those.
3. **The gate.** A case fails CI if it passed when recorded and fails now. A case that missed when recorded is listed as a known miss. `record` keeps the first answer Gemini gives, pass or miss, and never tries again for a pass.
4. **Only made-up data is committed**, since the repository is public: our cases and Gemini's answers to them. Web search is left out, because its recordings would hold other sites' page text.
5. **Not in this plan:** an AI judge, scoring real users' chats (their text is never logged), and web search.

## Global Constraints

- `run` needs no key and no network: it fails on any request without a recording and never falls back to live.
- Recordings live in `scripts/recordings/`, at most 5 MB in all. They hold no API key, header or thought signature.
- `run` finishes in under 2 minutes on CI.
- Recording uses the free quota: 500 chat calls and 1,000 embeddings a day, shared with the app. Every `record` takes `--max-calls` and stops at the first 429, keeping the cases already done. **Ask the user before each live recording.**
- The live scripts keep their commands and output.
- Never read or print `.env`. Tests first. Commits as in `CLAUDE.md`; ask before pushing.

## Review Focus

- A replay months later: "tomorrow" in a recorded call must still be in the future (Task 1's clock, tested in Task 3).
- A code change makes one more or one fewer model call than recorded: the case fails with a reason, never hangs or passes (Task 1).
- Ids: a recorded `delete_note(note_id=1)` must meet the same note, so each case gets its own chat and records databases (Task 3).
- A recording stopped half-way by a 429 must not leave a partial file that looks complete (Task 2).
- A developer's `.env` with feeds, books or a model set must not change a replay (Task 2).

## Files

| File | Job |
|---|---|
| `scripts/replay.py` (new) | Record and play back Gemini calls and embeddings; the fixed clock |
| `scripts/offline_evals.py` (new) | The suites, the gate, the scorecard and the commands |
| `scripts/recordings/` (new) | `routing/<case>.json`, `agents/<case>.json`, `documents.npz` with `documents.json` |
| `scripts/evaluate_documents.py` | Scoring split from the live embedder |
| `tests/test_replay.py`, `tests/test_offline_evals.py` (new) | Tests, with fake Gemini clients |
| `Makefile`, `.github/workflows/ci.yml`, `CLAUDE.md`, `pyproject.toml` | `make evals`, the CI step, docs, the dependency |

---

### Task 1: Record and play back

**Files:** Create `scripts/replay.py`, `tests/test_replay.py`. Modify `pyproject.toml` (`uv add --dev time-machine`).

**Produces:**
- `class Recorder(client)`: has `.aio.models.generate_content_stream`, `.aio.models.count_tokens` and `.models.embed_content`, passes calls on to `client`, and keeps `calls: list[dict]` (`{"request": <hash>, "chunks": [<response json>]}`) and `vectors: dict[str, list[float]]`.
- `class Player(calls, vectors)`: the same three methods from a recording. Chat calls are answered in order. `stale: bool`; `unused() -> int`. `count_tokens` answers 1.
- `class NoRecording(RuntimeError)`: no answer left, or an unknown text to embed.
- `request_hash(contents, config) -> str`: sha256 of the contents, system prompt and tool declarations as sorted JSON, without thought signatures.
- `vector_key(model, task_type, text) -> str`: sha256.
- `at(timestamp: float)`: context manager, `time_machine.travel(timestamp, tick=False)`. Only the wall clock stops; turn deadlines use the monotonic one.

- [ ] **Step 1: Failing tests** in `tests/test_replay.py`, on a small fake client that streams a text chunk, then a function call with a thought signature:
  - `test_a_recorded_stream_plays_back_the_same`: text, call name and arguments are equal chunk by chunk after `json.loads(json.dumps(calls))`; `"thought_signature"` is not in the JSON.
  - `test_a_changed_request_is_stale_but_still_answered`: another system prompt gives `player.stale is True` and the same chunks.
  - `test_an_extra_call_has_no_recording`: `pytest.raises(NoRecording)`; `test_a_call_too_few_is_counted`: `player.unused() == 1`.
  - `test_embeddings_are_found_by_text_not_order`, and an unknown text raises `NoRecording`.
  - `test_the_clock_stands_still`: inside `at(1_790_000_000)`, `int(time.time()) == 1_790_000_000`, also in `asyncio.to_thread`, and `time.monotonic()` still moves.
- [ ] **Step 2:** `DATABASE_KEY=test-key uv run pytest tests/test_replay.py -q`. Expected: import error.
- [ ] **Step 3:** Implement. Chunks are stored with `GenerateContentResponse.model_dump(mode="json", exclude_none=True)` and read with `model_validate`.
- [ ] **Step 4:** Same command. Expected: all pass. **Step 5:** Commit `test(evals): record and replay Gemini calls`.

### Task 2: The routing suite, the gate and the commands

**Files:** Create `scripts/offline_evals.py`, `tests/test_offline_evals.py`.

**Consumes:** Task 1; `evaluate_routing.load_cases, route_case, passed, documents_on_for`; `evaluate_web_search._isolated_app`; `eval_budget.Budget, is_quota_error, pick, NEWS_EVAL_FEED`; `tests.records_inprocess.InProcessStub`.

**Produces:**
- Recording file: `{"case", "model", "recorded_at", "passed", "calls", "vectors"}`. `case` is a copy of the case, so an edited case counts as stale. `vectors` is `{}` except for agent cases that search.
- `Result(id: str, was: bool | None, now: bool, stale: bool, reason: str)`; `was` is None with no recording.
- `regressions(results) -> list[Result]`: `was and not now`.
- `isolated(folder: Path)`: context manager; own chat and records databases in `folder`, records in process, books on, `NEWS_FEEDS` set to `NEWS_EVAL_FEED`, model `gemini-3.5-flash-lite`. It puts everything back.
- `record_suite(name, cases, client, folder, max_calls) -> str`, `run_suite(name, folder) -> list[Result]`, `scorecard(results_by_suite) -> str` (Markdown).
- Commands: `run [--suite S]` (exit code 1 on a regression) and `record --suite S [--core] [--only IDS] [--stale] [--max-calls N]`.

- [ ] **Step 1: Failing tests** with a fake Gemini and `tmp_path`:
  - record two cases, run them: both `now is True`, and the fake gets no further call.
  - patch `supervisor.known_agent` to return `None` after recording: that case is a regression and the command exits 1.
  - a case recorded as a miss that still misses is not a regression, and the scorecard lists it under "Known misses".
  - a changed router prompt gives `stale=True` and exit code 0.
  - a 429 on the second case leaves the first file whole and no second file (write to a temporary name, then rename).
  - a case with no recording is listed as "Not recorded" and does not fail.
  - `NEWS_FEEDS=""` and `RECORDS_BOOKS_ENABLED=0` in the environment do not change a result.
- [ ] **Step 2:** Run them; expected: import error. **Step 3:** Implement. After recording, `record` replays the case at once and refuses to save one whose replay is stale or scores differently, naming the first call that differs.
- [ ] **Step 4:** Tests pass. **Step 5:** Commit `feat(evals): replay the routing cases offline`.
- [ ] **Step 6 (live, ask first):** `record --suite routing --max-calls 110` (97 calls, about 10 minutes). Then `run --suite routing` twice, with the network off (`unshare -rn` or no key and no route); the two scorecards must be equal. Commit the recordings with their pass count in the message.

### Task 3: The agent suite

**Files:** Modify `scripts/offline_evals.py`, `tests/test_offline_evals.py`.

**Consumes:** Task 2; `evaluate_agents.load_cases, run_case, failed_checks`; `eval_documents_port` (seeded by `run_case`).

**Produces:** suite `"agents"`. `Result.reason` is the failed checks joined with spaces, `ran out of recorded answers`, or `N recorded answers not used`.

- [ ] **Step 1: Failing tests** with a fake Gemini:
  - "remind me to buy milk tomorrow", recorded at 2026-12-22 and replayed with the real clock in 2027 (`at` around the test): passes, one task exists.
  - a case that lists a note and then asks to delete `note_id=1` passes when another case with a note ran before it.
  - a case that searches memories replays its embedding with no client.
  - patch `gemini_chat.dispatch_tool_call` to return an error for `save_note`: the note case is a regression whose reason names `notes`.
- [ ] **Step 2:** Run; expected: unknown suite. **Step 3:** Implement: one `isolated` folder per case, and `at(recorded_at)` around seeding, the turn and the checks.
- [ ] **Step 4:** Tests pass. **Step 5:** Commit `feat(evals): replay whole agent turns offline`.
- [ ] **Step 6 (live, ask first):** `record --suite agents --core --max-calls 70`, then on another day the rest with `--max-calls 150`. Commit after each.

### Task 4: The document search suite

**Files:** Modify `scripts/evaluate_documents.py`, `scripts/offline_evals.py`, `tests/test_evaluate_documents.py`, `tests/test_offline_evals.py`.

**Produces:**
- `evaluate_documents.collect(cases, embed) -> dict`: today's scores for any `embed(text, task_type) -> list[float]`; `run` calls it with the live embedder.
- `evaluate_documents.found(cases, embed) -> dict[str, list[str]]`: for each question, what `backend.rag.search.search` itself returns with the default cut-offs (limit 6).
- `documents.npz` (float32, one row per key) and `documents.json` (`model`, `recorded_at`, the keys, and `passed` per question).
- Suite `"documents"`, one `Result` per question. Answerable: the right passage is in the first 5. Unanswerable: nothing is returned. The 8 on a document's own subject are known misses.

- [ ] **Step 1: Failing tests:** a hash-based fake embedder gives equal `found` before and after a save and load; setting `DOCUMENT_MIN_SCORE=0.99` turns answerable questions that keywords miss into regressions; `evaluate_documents.py report` on the saved baseline prints the same table as before the split.
- [ ] **Step 2:** Run; expected: `collect` missing. **Step 3:** Implement. **Step 4:** Tests pass. **Step 5:** Commit `feat(evals): replay document search offline`.
- [ ] **Step 6 (live, ask first):** `record --suite documents --max-calls 100` (73 embeddings, about a minute). Expected: 26 of 26 answerable and 6 of 14 unanswerable pass, as measured on 2026-12-22. Commit.

### Task 5: CI and docs

**Files:** Modify `Makefile` (`evals`), `.github/workflows/ci.yml`, `CLAUDE.md`.

- [ ] Add to the `backend` job, after the tests: `uv run python scripts/offline_evals.py run | tee -a "$GITHUB_STEP_SUMMARY"` with `shell: bash` (it sets `pipefail`) and `DATABASE_KEY: ci-only-test-key`, no Gemini key. The scorecard then shows on the run's page.
- [ ] Prove the gate: set `CANDIDATES = 1` in `backend/rag/search.py` or break `_amounts_not_journal`, run `make evals`, see exit code 1 and the case named, then put it back.
- [ ] Time `make evals`. Over 2 minutes: run the suites as three processes in parallel.
- [ ] `CLAUDE.md`: a commands row for `make evals`, and the rule: after changing a prompt, a tool declaration or the model, run the live evaluation, then `record --stale`; never record again only to make a failing case pass.
- [ ] Full backend suite, then commit `ci: run the offline evals`.

## Live quota needed

| Recording | Chat calls | Embeddings |
|---|---|---|
| Routing, 97 cases | about 97 | 0 |
| Agents, 16 core cases, then 37 more | about 50, then 110 | a few |
| Documents | 0 | 73 |

A change to the router's prompt makes nearly every routing and agent case stale. Renewing only the core ones takes about 75 calls.
