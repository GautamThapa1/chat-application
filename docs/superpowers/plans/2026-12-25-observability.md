# Observability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show every chat turn in Langfuse as a session, trace, spans, generations and scores, timed inside all four services, without storing anything a user wrote.

**Architecture:** One small recorder in `shared_common/` measures steps. Hooks at the places everything already passes through (the metered Gemini client, the tool wrapper, the graph's nodes, the gRPC channels, the service interceptor) use it, so features need no tracing code. A service returns its timings with its reply; only the web app sends, from one background thread.

**Tech Stack:** Python 3.12 standard library (`contextvars`, `queue`, `threading`, `http.client`, `json`), gRPC metadata, OTLP over HTTP/JSON, Langfuse Cloud. No new dependency.

**Spec:** this file, "Decisions" below (agreed in conversation, 2026-12-25).

## Decisions

| Topic | Decision |
|---|---|
| Session | One conversation: `c_` + the first 16 hex digits of HMAC-SHA256(secret key, conversation id). No user id is sent |
| Trace | One chat turn, from the session check to the end of the turn. 32 hex digits, random; the 12-character log trace id goes along as `log_trace` |
| Agent spans | One for each visit to a graph node. LangGraph leaves an agent to run its tools and comes back, so tool spans stand beside the agent's visits, not inside them |
| Generation | One Gemini streaming call: agent, model, tokens in and out, finish reason, time of the first chunk. Embedding calls are spans: no token count is known |
| Services | A caller asks with the metadata `x-steps: 1`. The reply's trailing metadata `x-steps` holds step names, parents, offsets and durations. Off: nothing is measured |
| Failed calls | A service that aborts, dies or times out returns no steps; the caller's span still shows the failure |
| Privacy | An allowed list of attribute names, and every text value must match `[A-Za-z0-9_.:/-]{1,64}`. Anything else is dropped, never sent |
| Repeated calls | 3 or more sibling RPC spans with one name become one span with `count` and `total_ms` |
| Scores | Set by code: `reply_not_empty`, `tool_errors`, `memory_check`, `web_outcome`, `web_problems`, `documents_found`. A check that did not run sends no score |
| Sending | A queue of 200 traces, batches of up to 10 every 5 s. Full, refused or unreachable: dropped and counted, never retried, never felt by the user |
| On/off | `TRACING_ENABLED` (`0`). On without all three `LANGFUSE_*` settings: one warning, and tracing stays off |
| Health | One log line a minute from the web app; separate from Langfuse and from `TRACING_ENABLED` |

**Langfuse, read from its docs 2026-12-25:** traces go to `POST /api/public/otel/v1/traces` (HTTP/JSON accepted), scores to `POST /api/public/scores` (a JSON array; may arrive before their trace). Headers: `Authorization: Bearer <secret key>`, `langfuse-project-id`, and for traces `x-langfuse-ingestion-version: 4`. Trace-level attributes must be on **every** span to filter by them. Limits: 5 MB a request; the free plan has 50,000 units a month and 30 days of access, and each trace, observation and score is a unit. At about 20 units a turn that is roughly 2,500 turns a month (an estimate; Task 8 measures it).

**Not confirmed by the docs read:** percentile and histogram charts. Task 8 checks them in the product.

**Not in this plan:** thumbs up/down, scores from the evaluation scripts, traces of background workers (indexing, embeddings, reminders, news) and of card answers, cost.

## Global Constraints

- No new dependency. Services never call Langfuse; Compose's `internal: true` network stays as it is.
- Never send or log message or reply text, titles, notes, tool arguments, search questions, usernames, user or conversation ids, or an exception's message.
- Tracing must never delay, change or fail a reply: no network call and no lock held for one in a turn's path; a failure in it is logged by type and dropped.
- Off by default, and off means no recording, no thread, no interceptor and no extra metadata.
- `backend.llm` and the services import only `shared_common`, never `backend.orchestrator` (`tests/test_layout.py`).
- The steps of a service fit 30 entries and 2,000 bytes; a trace fits 200 spans.
- Never read or print `.env`. Tests first. Commit to `main`; **ask before pushing** (a push deploys).

## Review Focus

1. **Stop pressed mid-reply:** the trace still arrives, `stopped`, with every open span closed. (Task 3)
2. **Two users chatting at once:** neither trace holds a span of the other. (Task 1)
3. **Langfuse down, slow or answering 429:** replies are as fast as before and memory stays flat. (Task 5)
4. **A long turn with hundreds of steps:** the trace is cut at 200 spans and says so (`dropped_spans`); the reply is unaffected. (Task 1)
5. **An odd tool or finish name made up by the model:** it is dropped, not sent. (Task 1)

## Files

| File | Responsibility |
|---|---|
| Create `shared_common/common/spans.py` | The recorder: spans, scores, allowed list, encoding for metadata |
| Create `backend/orchestrator/rpc_spans.py` | Client interceptors: a span for each RPC, and the service's steps under it |
| Create `backend/orchestrator/tracing.py` | `Tracer`: opens a turn's recording, builds OTLP JSON, sends it |
| Create `backend/orchestrator/health.py` | The health line |
| Create `scripts/measure_memory.py` | The 512 MB container test, with tracing on or off |
| Modify `backend/internal_auth.py`, `backend/sqlcipher.py` | Automatic timings in every service |
| Modify `backend/llm/usage.py`, `flow.py`, `embeddings.py`, `tools/wrappers.py`, `graph/graph.py` | Automatic spans and generations |
| Modify `backend/orchestrator/main.py`, `turns.py`, `grpc_session.py`, `attachments.py` | Wiring |

---

### Task 1: The recorder

**Files:** Create `shared_common/common/spans.py`; Test `tests/test_spans.py`

**Interfaces (Produces):**

```python
MAX_SPANS = 200; MAX_STEPS = 30; MAX_STEPS_BYTES = 2000

class Span:            # id: int, parent: int | None, name: str, kind: str,
                       # start: float, end: float | None (time.monotonic), ok: bool, attrs: dict
    def set(self, **attrs) -> None      # allowed names and values only
    def finish(self, ok: bool = True) -> None   # the first call wins

class Recording:       # spans: list[Span] (spans[0] is the root), scores: dict,
                       # wall_start_ns: int, dropped: int, closed: bool

@contextmanager
def recording(name: str, kind: str = "span") -> Iterator[Recording]
def current() -> Recording | None
def begin(name: str, kind: str = "span", **attrs) -> Span   # does not become the parent of later spans
@contextmanager
def step(name: str, kind: str = "span", **attrs) -> Iterator[Span]   # does; ok=False if it raises
def score(name: str, value: str | int | float | bool) -> None
def encode(rec: Recording) -> str       # compact ASCII JSON: [[name, parent index, start_ms, ms, ok], ...]
def attach(parent: Span, encoded: str) -> None   # adds those steps under `parent`; bad input adds nothing
```

Kinds: `span`, `rpc`, `tool`, `agent`, `generation`. With no open recording, or after it closed, `begin` and `step` give a shared do-nothing span and `score` does nothing. Allowed attributes: `agent model tokens_in tokens_out finish call first_ms count total_ms mode outcome tools_run model_calls dropped_spans log_trace`. Allowed scores: the six in Decisions. The current recording and parent live in one `ContextVar`; adding a span takes a `threading.Lock`, since tools run in threads. `recording` resets its variable as `log.trace_context` does (a close from another context must not raise).

- [ ] **Step 1: Write the failing tests**

```python
def names(rec): return [(s.name, rec.spans[s.parent].name if s.parent is not None else None) for s in rec.spans]

def test_steps_nest_and_siblings_do_not():
    async def go():
        with spans.recording("turn") as rec:
            async def one(name):
                with spans.step(name):
                    await asyncio.sleep(0)
            await asyncio.gather(one("a"), one("b"))
            with spans.step("outer"):
                await asyncio.to_thread(lambda: spans.begin("inner").finish())
        return rec
    assert names(asyncio.run(go())) == [("turn", None), ("a", "turn"), ("b", "turn"), ("outer", "turn"), ("inner", "outer")]

def test_a_failed_step_closes_and_gives_the_parent_back():
    with spans.recording("turn") as rec:
        with pytest.raises(ValueError), spans.step("bad"):
            raise ValueError("secret")
        spans.begin("next").finish()
    assert (rec.spans[1].ok, rec.spans[1].end is not None, rec.spans[2].parent) == (False, True, 0)

def test_spans_left_open_end_with_the_recording_as_failed():
    with spans.recording("turn") as rec:
        spans.begin("cut")
    assert rec.closed and rec.spans[1].end is not None and rec.spans[1].ok is False

def test_two_recordings_at_once_never_mix():
    async def turn(name):
        with spans.recording(name) as rec:
            for _ in range(20):
                with spans.step(f"{name}_step"):
                    await asyncio.sleep(0)
        return {s.name for s in rec.spans}
    async def go(): return await asyncio.gather(turn("a"), turn("b"))
    assert asyncio.run(go()) == [{"a", "a_step"}, {"b", "b_step"}]

@pytest.mark.parametrize("value", ["two words", "x" * 65, "नोट", None, ["a"], {"a": 1}])
def test_values_that_could_be_text_are_dropped(value):
    with spans.recording("turn") as rec:
        rec.spans[0].set(finish=value, title="Lease")   # `title` is not an allowed name
        spans.score("memory_check", value); spans.score("made_up", 1)
    assert rec.spans[0].attrs == {} and rec.scores == {}

def test_a_span_with_a_made_up_name_is_called_unknown():
    with spans.recording("turn") as rec:
        spans.begin("delete my notes please").finish()
    assert rec.spans[1].name == "unknown"

def test_a_long_turn_is_cut_and_counted():
    with spans.recording("turn") as rec:
        for _ in range(250): spans.begin("x").finish()
    assert (len(rec.spans), rec.dropped) == (200, 51)

def test_nothing_is_recorded_when_off_or_after_the_end():
    spans.begin("x").finish(); spans.score("tool_errors", 1)
    with spans.recording("turn") as rec: pass
    assert spans.current() is None and len(rec.spans) == 1

def test_service_steps_come_back_under_the_call():
    with spans.recording("SearchDocuments") as service:
        with spans.step("embed"): pass
    text = spans.encode(service)
    assert text.isascii() and len(text) <= 2000
    with spans.recording("turn") as rec:
        call = spans.begin("rag.SearchDocuments", "rpc"); spans.attach(call, text); call.finish()
    assert names(rec) == [("turn", None), ("rag.SearchDocuments", "turn"), ("SearchDocuments", "rag.SearchDocuments"), ("embed", "SearchDocuments")]

@pytest.mark.parametrize("bad", ["", "{", "[]", '[["a",5,0,1,true]]', "[" * 5000, '[["a b",null,0,1,true]]'])
def test_bad_steps_are_ignored_or_cleaned(bad):
    with spans.recording("turn") as rec:
        spans.attach(rec.spans[0], bad)
    assert all(re.fullmatch(r"[A-Za-z0-9_.:/-]{1,64}", s.name) for s in rec.spans)
```

- [ ] **Step 2:** `uv run pytest tests/test_spans.py -n 0` → FAIL, no module `spans`
- [ ] **Step 3: Implement.** `attach` centres the service's root inside the caller's span, since the two clocks are never compared. `encode` first joins repeated siblings (Decisions: 3 or more, any kind), then keeps the first `MAX_STEPS`, then drops from the end until it fits `MAX_STEPS_BYTES`.
- [ ] **Step 4:** same command → PASS
- [ ] **Step 5:** Commit `feat(tracing): a small recorder for steps and scores`

### Task 2: Every service times itself

**Files:** Modify `backend/internal_auth.py` (`checked`, `traced`), `backend/sqlcipher.py` (`connect`), `backend/llm/embeddings.py` (`embed_text`), `backend/rag/search.py`, `backend/records/search.py`, `backend/chat/chat_service.py`; Test `tests/test_internal_auth.py`, `tests/rag/test_server.py`, `tests/records/`, `backend/chat/test_internal_identity.py`

**Interfaces:** Consumes Task 1. Produces `STEPS_KEY = "x-steps"` in `backend/internal_auth.py`: request value `"1"` asks; the trailing metadata of the reply holds `spans.encode(...)`.

- [ ] **Step 1: Write the failing tests**, using each suite's existing server helper; read steps with `await call.trailing_metadata()`:
  - `test_steps_come_back_only_when_asked`: with `x-steps: 1` the first step's name is the method's; without it there is no `x-steps` key and `spans.recording` was not called (monkeypatched to fail).
  - `test_a_call_without_the_token_gets_no_steps`: UNAUTHENTICATED, no `x-steps`.
  - `test_an_aborted_call_still_aborts_the_same_way` with steps asked for: code and details unchanged.
  - rag `test_a_search_returns_its_steps`: names include `load_passages`, `embed`, `vector_search`, `keyword_search`; the query's text is not in the metadata.
  - records `SearchItems` with a keyword and a vector: names include `compare_vectors`, `rank_keywords`.
  - chat `GetTurnContext`: `prepare_turn`, `begin_turn`; `SaveTurn`: `save_turn`. Auth `AuthenticateSession`: `open_db`.
- [ ] **Step 2:** run them → FAIL (no `x-steps`)
- [ ] **Step 3: Implement.** In `checked` and `traced`, when asked: open `spans.recording(name)` around identity and handler, and `context.set_trailing_metadata(((STEPS_KEY, text),))` after the handler returns. Streaming handlers are left alone. `sqlcipher.connect` wraps itself in `step("open_db")`, `embed_text` its call in `step("embed")`; the other names above are one `with spans.step(...)` each around the phase they name. If encoding fails, log the error's type and answer without steps.
- [ ] **Step 4:** run them, then `uv run pytest tests/test_layout.py -n 0` → PASS
- [ ] **Step 5:** Commit `feat(services): return the time of each step when asked`

### Task 3: Generations, tools and agents record themselves

**Files:** Modify `backend/llm/usage.py`, `flow.py`, `tools/wrappers.py`, `graph/graph.py`, `web_search.py` (`search_all`, `extract`), `weather.py` (its request); Test `backend/llm/test_spans_in_turns.py`

**Interfaces:** Consumes Task 1. Produces `TurnUsage.last_call: Span | None`; `graph.UNTRACED = {"handoff", confirm.PARK, confirm.CONFIRM}`; every other node goes through `_add_node(builder, name, node)`, which wraps it in `step(name, "agent")`, except `<agent>_tools` nodes, whose tools record themselves.

- [ ] **Step 1: Write the failing tests** (the fake clients of `backend/chat/test_turn_logging.py`; run each turn inside `spans.recording("turn")`):
  - `test_a_turn_with_a_tool_records_its_shape`: for `list_notes` then an answer, the names under the root in order are `router`, `notes`, `list_notes`, `notes`, and each agent span holds one `generation`.
  - `test_a_generation_carries_its_cost`: `agent == "notes"`, `model == "test-model"`, `tokens_in == 300`, `tokens_out == 15`, `finish`, `call == 2`, and `first_ms` ≥ 0.
  - `test_a_tool_that_answers_an_error_is_marked_failed`; `test_a_tool_that_raises_is_closed`.
  - `test_stop_closes_every_span`: cancel during the second model call; every span has an `end`, and the open generation has `ok is False`.
  - `test_every_graph_node_is_traced`: compile `build_graph()` with `_add_node` recording names; its nodes are exactly those names plus `UNTRACED` plus the `_tools` nodes.
  - `test_only_the_metered_client_makes_model_calls`: an AST scan of `backend/llm` (tests and `fake_async.py` left out) finds `generate_content_stream` called only on a `gemini_aio` name or key, in `usage.py`, in `gemini_keys.py`, and in the unused `gemini_chat.run_turn`.
  - `test_web_and_weather_steps`: `web_search`, `read_pages`, `weather_request` appear for those turns.
- [ ] **Step 2:** `DATABASE_KEY=test-key uv run pytest backend/llm/test_spans_in_turns.py -n 0` → FAIL
- [ ] **Step 3: Implement.** The generation starts with `begin("model_call", "generation", model=...)` in `usage._Models.generate_content_stream` and ends in `_counted`'s `finally`, `ok` only if the stream ran to its end; `begin`, not `step`, because a generator must not change its reader's context. `flow.model_step` sets `agent`, `finish` and `call` on `usage.last_call` (span attributes may be set after `finish`, until the recording closes).
- [ ] **Step 4:** same command, then `DATABASE_KEY=test-key uv run pytest backend/chat/test_turn_logging.py backend/llm -n auto` → PASS
- [ ] **Step 5:** Commit `feat(agent): record model calls, tools and agents as spans`

### Task 4: Scores from code

**Files:** Modify `backend/llm/graph/nodes.py`, `supervisor.py` (the three `EMPTY_REPLY` places), `memory_check.py` (`checked`), `web.py` (`_Work.log`), `backend/llm/flow.py` (`tool_step`), `backend/orchestrator/turns.py` (`_generate`); Test `backend/llm/test_scores.py`

**Interfaces:** Consumes `spans.score`. Produces the six scores: `reply_not_empty` (bool; true on a completed turn unless an `EMPTY_REPLY` was used), `tool_errors` (count of `error` outcomes, sent also as 0), `memory_check` (`ok|rewritten|refused|unchecked`), `web_outcome` (the log line's word), `web_problems` (int), `documents_found` (bool, only when `control.document_state` has `hits`).

- [ ] **Step 1: Write the failing tests:** one per score with its exact value, plus `test_a_check_that_did_not_run_sends_no_score` (a plain answer gives exactly `{"reply_not_empty": True, "tool_errors": 0}`) and `test_a_failed_turn_has_no_reply_score`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement, one `spans.score` beside each existing log line. **Step 4:** run → PASS
- [ ] **Step 5:** Commit `feat(agent): score each turn by what code already checks`

### Task 5: The sender

**Files:** Create `backend/orchestrator/tracing.py`; Test `tests/orchestrator/test_tracing.py` (a local `http.server` stands in for Langfuse)

**Interfaces (Produces):**

```python
class Tracer:
    def __init__(self, host: str, secret_key: str, project_id: str, *, interval: float = 5, size: int = 200) -> None
    @contextmanager
    def turn(self, conversation_id: int, name: str = "chat_turn") -> Iterator[Recording]   # queues it when it ends
    def start(self) -> None
    def stop(self, timeout: float = 5) -> None     # sends what is queued, then gives up
    dropped: int
def from_env() -> Tracer | None                    # TRACING_ENABLED, LANGFUSE_HOST, LANGFUSE_SECRET_KEY, LANGFUSE_PROJECT_ID
def otlp(turns: list[tuple[str, str, Recording]]) -> dict      # (trace id, session, recording)
def scores(trace_id: str, rec: Recording) -> list[dict]        # id f"{trace_id}-{name}"
```

Mapping: `langfuse.session.id`, `langfuse.trace.name` and `langfuse.trace.metadata.{mode,outcome,log_trace}` on every span; `langfuse.observation.type` (`generation`, `tool`, `agent`, else `span`); `langfuse.observation.model.name`; `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens`; `langfuse.observation.completion_start_time` (ISO 8601); every other attribute as `langfuse.observation.metadata.*`. Times are strings of nanoseconds: `wall_start_ns` plus the monotonic offset. A failed span has status code 2. Score types: bool → `BOOLEAN` with 1 or 0, number → `NUMERIC`, text → `CATEGORICAL`.

- [ ] **Step 1: Write the failing tests**
  - `test_a_turn_arrives_with_its_parents_and_headers`: path, the three headers, a 32-digit trace id, 16-digit span ids, each `parentSpanId` naming a span of the trace, the root with none; all spans carry the session.
  - `test_the_session_is_stable_and_hides_the_id`: same for the same conversation across two `Tracer`s with one key, different for another, and `"12345"` is nowhere in the body.
  - `test_scores_have_types_and_stable_ids`.
  - `test_repeated_calls_become_one_span`: 5 `chat.PutCheckpointWrites` → one span, `count` 5; 2 stay two; a failed one is never joined.
  - `test_a_dead_or_slow_server_never_holds_a_turn`: the server sleeps 3 s; 300 turns end in under 1 s together, `dropped >= 90`, and the queue never exceeds 200.
  - `test_a_429_waits_and_drops`: honours `Retry-After` up to 60 s, no resend of that batch, one WARNING with the status only.
  - `test_the_key_never_reaches_a_log_line`.
  - `test_off_unless_everything_is_set`: `from_env()` is `None` for `0`, and for `1` with a setting missing (one WARNING naming the setting).
  - `test_https_only`: a host that is neither `https://` nor `http://` on localhost or a private address is refused with a WARNING.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement: one daemon thread; one connection per batch, 10 s timeout; a body over 4 MB is sent in halves. **Step 4:** run → PASS
- [ ] **Step 5:** Commit `feat(tracing): send turns to Langfuse in the background`

### Task 6: Wire it into the web app

**Files:** Create `backend/orchestrator/rpc_spans.py`; Modify `main.py`, `turns.py`, `grpc_session.py` (`_TurnStream`); `compose.yaml`, `render.yaml`, `README.md`; Test `tests/orchestrator/test_rpc_spans.py`, `test_turns.py`, `test_main.py`

**Interfaces:** Consumes Tasks 1 to 5. Produces:
- `rpc_spans.AsyncSpans(grpc.aio.UnaryUnaryClientInterceptor)` and `SyncSpans(grpc.UnaryUnaryClientInterceptor)`: with an open recording, `step("<proto package>.<Method>", "rpc")` around the call, `x-steps: 1` added to its metadata, the reply's steps attached, `ok` from the status code. Otherwise the call passes through untouched.
- `TurnRunner(..., tracer: Tracer | None = None)` and `TurnRunner.trace(request)`: the tracer's `turn(...)`, or a null context.

- [ ] **Step 1: Write the failing tests**
  - Interceptors, async and sync, against a real server: the span, the service's steps under it, a NOT_FOUND still raised with its details and marked failed, a cancelled call closed, no `x-steps` sent outside a recording.
  - `test_a_whole_turn_makes_one_trace` (real chat server, fake Gemini, stand-in Langfuse): contains `auth.AuthenticateSession`, `chat.GetTurnContext`, `router`, `chat.SaveTurn`; root attributes `mode`, `outcome`, `model_calls`, `first_ms`, `log_trace`.
  - Outcomes `completed`, `stopped`, `error`, `limited`: one trace each, the same events to the browser as with no tracer.
  - `test_naming_a_chat_is_its_own_trace_in_the_same_session` (`name="chat_title"`).
  - `test_no_user_text_reaches_langfuse`: a turn with tools, a memory, a document search and a failing tool, all holding the marker string; it is in no byte the stand-in received.
  - `test_main`: off builds channels exactly as today and starts no thread; on installs both interceptors and calls `start`, then `stop` at shutdown.
- [ ] **Step 2:** run → FAIL
- [ ] **Step 3: Implement.** `_TurnStream.__aiter__` opens `runner.trace(request)` around the session check and the turn. `first_ms` is set at the first `chunk` event. `_name_chat` opens its own trace. Settings: `TRACING_ENABLED` (`0`), `LANGFUSE_HOST` (`https://cloud.langfuse.com`), `LANGFUSE_SECRET_KEY` and `LANGFUSE_PROJECT_ID` (`sync: false` on Render), for the web app only.
- [ ] **Step 4:** run them, then `DATABASE_KEY=test-key make test` and `make evals` at the same time → PASS
- [ ] **Step 5:** Commit `feat(tracing): trace each chat turn, off by default`

### Task 7: The health line

**Files:** Create `backend/orchestrator/health.py`; Modify `backend/proto/rag.proto` (`DocumentUsageResponse.waiting_chunks = 6`) → `make proto`, `backend/rag/documents.py` (`usage`), `backend/rag/server.py`, `backend/orchestrator/attachments.py` (`upload_turn` counts who waits), `turns.py` (`active_turns` property), `main.py`, `compose.yaml`, `render.yaml`, `README.md`; Test `tests/orchestrator/test_health.py`, `tests/rag/test_server.py`

**Interfaces:** Produces `process_memory(proc: Path = Path("/proc")) -> dict[str, int]` (MB of `RssAnon` by `web|chat|records|rag|auth`, told by the command line) and `async def run(state, seconds: float) -> None`. Line, with the same values in `extra={"health": {...}}` and `"health"` added to `log.EXTRAS`:
`Health rss_mb=web:101,chat:70,records:28,rag:61,auth:24 active_turns=2 uploads_waiting=0 index_queue=14`

- [ ] **Step 1: Failing tests:** a fake `/proc` with the five commands and an unreadable one; the exact line; `index_queue=-` when documents are off or rag does not answer in 2 s; one failing pass logs its type and the next still runs; `HEALTH_LOG_SECONDS=0` starts nothing; `waiting_chunks` counts passages with no vector.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement; `HEALTH_LOG_SECONDS` is `0` in code, `60` in Compose and Render. In Compose each service has its own container, so only the web app's memory shows. **Step 4:** run → PASS
- [ ] **Step 5:** Commit `feat(ops): one health line a minute`

### Task 8: Measure, check live, document

**Files:** Create `scripts/measure_memory.py`; Modify `CLAUDE.md`, `README.md`, this file

- [ ] **Step 1: The memory script.** `uv run python scripts/measure_memory.py [--tracing]`: the image under `deploy/start.sh` in a throwaway 512 MB container on an internal network, no real key, a stand-in Langfuse on the host. Phases as measured 2026-12-25 (idle; one 4 MB PDF; ten at once; three chat PDFs) plus 30 failed chat turns, so traces flow. Prints peak total, peak anonymous memory and out-of-memory kills. Ends in about a minute and always removes its container and network.
- [ ] **Step 2: Gate.** Build the image, run without and with `--tracing`. Baseline: idle 297 MiB, peak 448. **With tracing the peak grows by under 10 MiB and stays under 470, with no kill.** If not, tracing stays off on Render; report the numbers.
- [ ] **Step 3: Checks.** `DATABASE_KEY=test-key make test`, `cd frontend && npm test`, `npm run build`, `make evals`.
- [ ] **Step 4: Live, after the user agrees and has set the three `LANGFUSE_*` values** (about 10 Gemini calls): in Compose, a plain answer, a task, a document question, a web question and a Stop. In Langfuse check the timeline, parents, tokens, session and scores; count the units of a turn; see whether percentiles and a histogram can be charted. Do the smoke check of `CLAUDE.md`. Record what was seen here, and what was not checked.
- [ ] **Step 5: Document.** `CLAUDE.md`: a "Tracing" part (hooks, allowed list, "a new feature needs no tracing code; a phase inside a service gets `with spans.step(...)`; a new attribute or score goes on the allowed list"), the settings, Langfuse added to the invariant on outside calls. README: how to turn it on.
- [ ] **Step 6:** Commit `docs(tracing): measured memory, settings and rules`. Ask before pushing.

## Results, 2026-12-25

- **Memory** (`scripts/measure_memory.py`, three runs each way, one after another; the test now has 30 answered
  chat turns, so its peak is not comparable with the 448 MiB baseline above):

  | | Idle, programs' own | After 30 turns | Highest, programs' own | Highest, with file cache | Kills |
  |---|---|---|---|---|---|
  | Off | 284 MiB | 322 to 323 | 405 to 418 | 471 to 489 | 0 |
  | On | 284 MiB | 324 to 325 | 402 to 410 | 467 to 472 | 0 |

  Growth is under the gate's 10 MiB. The gate's 470 MiB was missed by the test itself, with tracing off too.
- **Units:** a plain answer was 49 spans, not the 20 estimated. Steps inside a service under 10 ms are now left out:
  30 spans, about 33 units with the trace and its scores, so roughly 1,500 turns a month on the free plan.
- **Checks:** backend 2,763, frontend 412, build and offline evals passed.
- **Live check**, five turns (plain, task, Stop, document, web): 9 traces and 169 spans read back from Langfuse, no span
  without its parent, sessions, tokens and scores right, none of the test's words found. About 38 units for a new chat's first message.
  Found and fixed: repeated calls joined into one bar ran from the first to the last (a 10 s "PutCheckpoint"); the
  bar is now as long as their work. Percentiles and histograms: its metrics API has both.
- **Not done:** the browser smoke check.
