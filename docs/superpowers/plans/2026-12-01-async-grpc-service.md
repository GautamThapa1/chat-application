# Async gRPC Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve every RPC from an async gRPC server with the async Gemini client, so Stop cancels an in-flight model request immediately and every model call streams.

**Architecture:** `grpc.aio` server with an async auth interceptor. Async servicer methods run SQLite work through `asyncio.to_thread`. The LangGraph agent runs async (`graph.astream`, async nodes on `client.aio`, tools dispatched in threads). `StreamMessage` relies on gRPC task cancellation for Stop.

**Tech Stack:** Python 3.12, grpcio (`grpc.aio`), google-genai (`client.aio`), LangGraph, SQLCipher, pytest + pytest-asyncio (already in the dev group).

**Spec:** `docs/superpowers/specs/2026-12-01-async-grpc-service-design.md`

## Global Constraints

- No proto changes. `make proto` produces no diff. No orchestrator or frontend changes.
- The stream event order and contents are unchanged: `started`, `chunk` (with offsets), `tool_result`, then exactly one of `completed`/`cancelled`/`error`. Error text stays `_CHAT_STREAM_ERROR_MESSAGE`.
- Save rules are unchanged (CLAUDE.md "Chat pipeline" step 6). The service writes nothing for a cancelled stream.
- **No blocking call on the event loop.** Every `db.*`, `memory_store.*`, `dispatch_tool_call`, sync Gemini call and checkpointer method runs via `asyncio.to_thread`.
- A transaction never spans an `await`: each `to_thread` wraps a complete synchronous unit.
- Auth stays default-deny. The public methods are exactly Register, Login, Logout and ValidateSession. Client and bidirectional streaming get `UNIMPLEMENTED`.
- Limits: `max_concurrent_streams=40` (`RESOURCE_EXHAUSTED` "Too many active chat streams."), a 32-thread default executor, `TURN_TIMEOUT_SECONDS` (180), Gemini 60 s × 2 attempts (`build_http_options`, unchanged).
- Commits use `type(scope): summary` on `main`. Don't push without asking.
- Before each commit, run `DATABASE_KEY=test-key make test`. At the end, also run `make proto` (no diff) and `cd frontend && npm test && npm run build`.

## Review Focus

1. **Stop while a tool is running in a thread.** The tool finishes and its write stays. No further model call. The stream ends with no `completed`. → Task 4 `test_stop_during_tool_keeps_write_and_starts_nothing`.
2. **Stop during the final save.** The shielded save either fully commits or never starts; no partial rows. → Task 4 `test_cancel_during_save_never_half_writes`.
3. **One slow database call stalls everyone.** A ping RPC answers in under 200 ms while a 0.5 s database call runs in another stream. → Task 3 `test_slow_db_call_does_not_block_other_rpcs`.
4. **Streaming after tools loses the confirmation prompt or the "cut off" note.** Both still appear in the joined text. → Task 1 `test_after_tools_stream_appends_confirmation_prompt` and `test_after_tools_stream_keeps_incomplete_note`.
5. **The auth `ContextVar` is lost inside `to_thread`.** `current_user_id()` returns the caller inside thread-run handlers (`to_thread` copies the context). → Task 3 `test_current_user_visible_inside_thread_work`.

---

## File Structure

| File | Change |
|---|---|
| `backend/service/gemini/agent/nodes.py` | Task 1: stream the call after tools. Task 2: async nodes and `_content_from_stream` |
| `backend/service/gemini/agent/supervisor.py` | Task 2: async `router_node` |
| `backend/service/gemini/agent/graph.py` | Task 2: async tools node (`ainvoke`) |
| `backend/service/gemini/tools/wrappers.py` | Task 2: `coroutine=` running dispatch in a thread |
| `backend/service/checkpoint_store.py` | Task 2: `aget_tuple`/`alist`/`aput`/`aput_writes` |
| `backend/service/gemini_chat.py` | Task 2: `bounded_contents_async` |
| `backend/service/gemini/client.py`, `runner.py` | Task 2: `build_initial_contents_async`, `run_turn_async` |
| Create `backend/service/gemini/fake_async.py` | Task 2: `AsyncModelsAdapter` that wraps a sync fake models object for tests (no production use) |
| `backend/service/auth_interceptor.py` | Task 3: `grpc.aio.ServerInterceptor` |
| `backend/service/chat_service.py` | Task 2: bridge. Task 3: async servicer and `create_server`. Task 4: cancellation, shield, timeout |
| `backend/service/main.py` | Task 3: `asyncio.run(main())` |
| Tests | `backend/service/test_chat_stream*.py`, `test_interceptor.py`, `test_stopped_drafts.py`, `tests/service/test_{supervisor,agent_checkpoints,defect_fixes}.py`, `tests/orchestrator/test_grpc_session.py` |
| `CLAUDE.md` | Task 5 |

---

### Task 1: Stream the model call after tools (still sync)

**Files:**
- Modify: `backend/service/gemini/agent/nodes.py` (the `else:` branch about lines 210–255)
- Test: `backend/service/test_chat_stream.py`, plus the fakes in `tests/service/test_supervisor.py`, `test_agent_checkpoints.py`, `test_defect_fixes.py` and `backend/service/test_chat_stream_integration.py`

**Interfaces:**
- Produces: in `_agent_step`, the later call uses `gemini_client.models.generate_content_stream` and `_content_from_stream(stream, writer, "\n\n" if emitted_text else "")`. When no tool calls come back:
  - streamed text is empty → `ValueError("Gemini returned an empty tool response.")`
  - a `confirmation_prompt` not in the text → emit `chunk` `"\n\n" + confirmation_prompt`
  - `_incomplete_note(finish_reason)` → emit `chunk` `"\n\n" + note`
  - The returned `AIMessage.content` is the joined text. Nodes no longer emit `final`.
- Joined text equals what the old `final` event carried.

- [ ] **Step 1: Write the failing tests** in `test_chat_stream.py`, using its `_GeminiClient` fake. Change the fake so later calls are also served by `generate_content_stream`, one response list per call:
  - `test_call_after_tools_streams_in_chunks`: call 1 yields a tool call. Call 2 yields text parts "A", "B", "C". Expect `chunk` events `"\n\nA"` (or `"A"` if call 1 emitted no text), `"B"`, `"C"`, and `completed.full_text` equal to their join.
  - `test_after_tools_stream_appends_confirmation_prompt`: a clear-notes tool flow. The last chunk ends with the confirmation prompt.
  - `test_after_tools_stream_keeps_incomplete_note`: call 2's final chunk has `finish_reason=MAX_TOKENS`. The text ends with "[This reply was cut off at the length limit.]".
- [ ] **Step 2: Run** `DATABASE_KEY=test-key uv run pytest backend/service/test_chat_stream.py -q`. Expected: the 3 new tests FAIL (the fake raises "Unexpected non-streaming Gemini call").
- [ ] **Step 3: Implement the Interfaces change above.** Update the other fakes listed under Files so their scripted second responses come through `generate_content_stream`. Their `generate_content` should raise.
- [ ] **Step 4: Run** `DATABASE_KEY=test-key make test`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat(agent): stream the model reply after tool calls`

### Task 2: Async agent path, bridged from the sync server

**Files:**
- Modify: `nodes.py`, `supervisor.py`, `graph.py`, `tools/wrappers.py`, `checkpoint_store.py`, `gemini_chat.py`, `gemini/client.py`, `gemini/runner.py`, `chat_service.py` (stream handler only)
- Create: `backend/service/gemini/fake_async.py`
- Test: the same test files as Task 1, plus `tests/service/test_gemini_langgraph_adapter.py`

**Interfaces:**
- `app_context` gains `"gemini_aio"` (`client.aio`, or a fake with `.models.generate_content_stream` / `.models.count_tokens` as `async def`). `"gemini_client"` stays the sync client for tools.
- `async def _content_from_stream(stream, writer, separator="") -> tuple[Content, list, str, Any]`, consuming `async for`. The stream comes from `await aio.models.generate_content_stream(...)`.
- Async node functions: the `make_agent_node(spec)` node, and `router_node`. Synchronous `handoff_node` and routing are unchanged.
- `graph._tools_node(spec)` returns an `async def` that calls `await tool_node.ainvoke(...)` once per call, in order.
- `make_dispatch_tool` builds `StructuredTool.from_function(func=execute, coroutine=aexecute, ...)`. `aexecute` runs `await asyncio.to_thread(execute_body, ...)` (`control.checkpoint()` included in the thread body).
- `SqlCipherSaver`: `aget_tuple`, `alist` (async generator over `list`), `aput`, `aput_writes`, `adelete_thread`. Each wraps its sync twin in `asyncio.to_thread`.
- `async def bounded_contents_async(message, aio_client, model, history) -> list[Content]`: the same algorithm as `bounded_contents_sync`, using `await aio_client.models.count_tokens`. `build_initial_contents_async` calls it.
- `async def run_turn_async(message, gemini_client, gemini_aio, model, history, user_id, request_id, *, control) -> AsyncIterator[TurnEvent]`. It uses `graph.astream(..., stream_mode="custom")`, with the same event mapping and the same `finally` (`aclose`, then `keep_latest` via `to_thread`).
- **Bridge (temporary, removed in Task 3):** `ChatServicer` gets `gemini_aio` (default `gemini_client.aio` when present). The stream handler drives `run_turn_async` from a private loop: `loop = asyncio.new_event_loop()`, `loop.run_until_complete(agen.__anext__())` per event, with `aclose` and `loop.close()` in `finally`. The cancel check stays between events.
- `fake_async.AsyncModelsAdapter(sync_models)` provides async `generate_content_stream`, which returns an async iterator over the sync fake's generator, and async `count_tokens`. `as_async_client(sync_client)` returns an object with `.models = AsyncModelsAdapter(sync_client.models)`. Tests pass it as `gemini_aio`.

- [ ] **Step 1: Write the failing tests:**
  - `test_run_turn_async_yields_same_events_as_sync` in `test_chat_stream.py`: same fake, both runners, the same list of `(kind, payload)` events.
  - `test_checkpointer_async_methods_round_trip` in `tests/service/test_agent_checkpoints.py`: `await saver.aput(...)` then `await saver.aget_tuple(...)` returns the checkpoint.
  - `test_bounded_contents_async_matches_sync` in `tests/service/test_gemini_chat.py`: same history and limit, same result.
- [ ] **Step 2: Run them.** Expected: FAIL (`run_turn_async`, `aput` and `bounded_contents_async` are undefined).
- [ ] **Step 3: Implement the Interfaces changes above.** Switch fakes in tests to also pass `gemini_aio=as_async_client(fake)`.
- [ ] **Step 4: Run** `DATABASE_KEY=test-key make test`. Expected: all PASS.
- [ ] **Step 5: Commit** `refactor(agent): run the agent graph on the async Gemini client`

### Task 3: `grpc.aio` server, async interceptor, async RPCs

**Files:**
- Modify: `auth_interceptor.py`, `chat_service.py`, `main.py`
- Test: `backend/service/test_interceptor.py`, `test_chat_stream*.py`, `test_stopped_drafts.py`, `tests/orchestrator/test_grpc_session.py`, and any test calling servicer methods directly

**Interfaces:**
- `class AuthInterceptor(grpc.aio.ServerInterceptor)`, with `async def intercept_service(continuation, details)`:
  - Same public set and the same deny rules.
  - Unary-unary wrapped by `async def authenticated(request, context)`.
  - Unary-stream wrapped by an async generator.
  - The session lookup is `await asyncio.to_thread(db.get_session_user, token)`.
  - `await context.abort(...)` on failure.
- `ChatServicer`: every RPC is `async def`. Database work goes through `await asyncio.to_thread(fn, ...)`. Handlers with several database steps move them into one private sync helper called once. `context.abort` and `_abort_invalid` become awaited (`async def _abort_invalid(context, exc)`).
- `StreamMessage` is an async generator:
  - stream slots via `asyncio.Semaphore(max_concurrent_streams)`; refuse when `locked()`
  - history loading and saves via `to_thread`
  - `async for` over `run_turn_async`
  - delete the bridge
  - Cancellation handling as today (`GeneratorExit`/`TurnStopped`), plus `asyncio.CancelledError` re-raised with nothing saved (full semantics in Task 4).
- `def create_server(port=50051, host=None, gemini_client=None, model=None, max_concurrent_streams=40) -> grpc.aio.Server`: unstarted, the caller awaits `start()`.
- `main.py`: `async def main()`, sets `loop.set_default_executor(ThreadPoolExecutor(max_workers=32))`. SIGTERM goes through `loop.add_signal_handler` and triggers `await server.stop(5)`. The worker, backup and shutdown order are unchanged. The entry point is `asyncio.run(main())`.
- Test helper: an async fixture `aio_stub` (pytest-asyncio) that starts `create_server` on a free port and yields `chat_pb2_grpc.ChatServiceStub(grpc.aio.insecure_channel(...))`. Existing sync-stub tests may instead start the aio server on a background thread loop; pick one style per file.

- [ ] **Step 1: Write the failing tests** in `test_interceptor.py`:
  - `test_slow_db_call_does_not_block_other_rpcs`: monkeypatch `db.list_conversations` to `time.sleep(0.5)`, start that RPC, then time `ValidateSession` and assert it takes under 0.2 s.
  - `test_current_user_visible_inside_thread_work`: an authenticated RPC whose patched database function records `current_user_id()`, and that value equals the caller.
  - Port the existing interceptor cases (missing token, public methods, streaming refusal) to `aio_stub`.
- [ ] **Step 2: Run** `DATABASE_KEY=test-key uv run pytest backend/service/test_interceptor.py -q`. Expected: FAIL, because `aio_stub` and the async interceptor don't exist yet. The timing test may pass on today's 50-thread server; that's fine. It's a guard that the aio server keeps database work off the loop.
- [ ] **Step 3: Implement the Interfaces changes above,** converting tests as you go.
- [ ] **Step 4: Run** `DATABASE_KEY=test-key make test`. Expected: all PASS.
- [ ] **Step 5: Smoke run:** `docker compose up --build -d`, then log in, send a message with a tool call, and check `docker compose logs service` shows no errors. Expected: the reply streams and is saved.
- [ ] **Step 6: Commit** `feat(service): serve RPCs from an async gRPC server`

### Task 4: Stop cancels the in-flight call; safe saves; turn timeout

**Files:**
- Modify: `chat_service.py` (`StreamMessage`)
- Test: `backend/service/test_chat_stream.py`, `test_stopped_drafts.py`

**Interfaces:**
- On `asyncio.CancelledError` anywhere in the turn: set `control.cancelled` (for tool threads), log "StreamMessage cancelled", save nothing, re-raise.
- The post-generation save (`replace_edited_turn` / `replace_assistant_response` / `save_conversation`) runs as `await asyncio.shield(asyncio.to_thread(_save_reply, ...))`. If cancelled while shielded, await the shielded task to completion before re-raising.
- The turn is wrapped in `async with asyncio.timeout(TURN_TIMEOUT_SECONDS)`. `TimeoutError` maps to the same `error` event as `TurnTimedOut`.

- [ ] **Step 1: Write the failing tests:**
  - `test_stop_aborts_in_flight_gemini_call`: the fake aio stream awaits an `asyncio.Event` that never fires and records `CancelledError`. Cancel the client call after `started`. Assert the server handler finishes within 1.0 s, the fake saw `CancelledError`, and no messages are saved.
  - `test_stop_during_tool_keeps_write_and_starts_nothing`: a patched `dispatch_tool_call` sleeps 0.3 s and then saves a note. Cancel during the sleep. The note exists, the fake's call count stays at 1, and no `completed` is sent.
  - `test_cancel_during_save_never_half_writes`: patch `db.save_conversation` to sleep 0.3 s, then call the real one. Cancel during the sleep. Afterwards the conversation has either both messages or neither (assert both, because the shield completes it).
  - `test_turn_timeout_sends_error`: patch `TURN_TIMEOUT_SECONDS=0.2` with a fake stream that never ends. One `error` event with the generic message.
- [ ] **Step 2: Run them.** Expected: FAIL on timing and timeout.
- [ ] **Step 3: Implement the Interfaces changes above.**
- [ ] **Step 4: Run** `DATABASE_KEY=test-key make test`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat(service): stop cancels the in-flight Gemini request`

### Task 5: Docs and final checks

**Files:** Modify `CLAUDE.md`

- [ ] **Step 1: Update CLAUDE.md:**
  - Architecture: the service is `grpc.aio`, and database work runs in a 32-thread pool.
  - Chat pipeline step 6: "The service notices cancellation only after its blocking Gemini read returns" becomes "Stop cancels the in-flight Gemini request; a tool already running finishes; the final save is shielded".
  - Agent: remove the streaming limitation, and note `run_turn_async` / `gemini_aio`.
  - Conventions: "Never block the event loop: wrap sync work in `asyncio.to_thread`".
  - Remove any "50 threads" mention.
- [ ] **Step 2: Run** `DATABASE_KEY=test-key make test`, `make proto && git diff --exit-code backend/generated/`, and `cd frontend && npm test && npm run build`. Expected: all pass, and the proto diff is empty.
- [ ] **Step 3: Commit** `docs: describe the async service`
