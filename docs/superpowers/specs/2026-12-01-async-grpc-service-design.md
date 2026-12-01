# Async gRPC Service — Design

**Date:** 2026-12-01 · **Status:** awaiting approval

## Why

The service runs each chat reply on one of 50 threads, with at most 40 streams at once, using
blocking Gemini calls. This causes two problems users can see:

1. **Stop is slow and wasteful.** A cancel is only noticed after the current blocking Gemini read
   returns. Until then the reply keeps a thread and keeps spending tokens, for up to 60 s × 2
   attempts.
2. **Streaming stops after tools.** Only an agent's first model call streams
   (`nodes.py:185`). The call after tools uses `generate_content` (`nodes.py:222`), so its text
   arrives all at once.

The user chose to fix both by moving the service to an async gRPC server with the async Gemini
client (approach A below).

## Goals

- Stop takes effect right away: the in-flight Gemini request is abandoned within about one event
  loop tick, and no further model or tool call starts.
- Every model call streams: the router, an agent's first call, and calls after tools.
- `grpc.aio` serves every RPC, and slow work never blocks the event loop.
- Behaviour visible to the orchestrator does not change: same proto, same events in the same
  order (`started`, `chunk` with offsets, `tool_result`, then exactly one of
  `completed`/`cancelled`/`error`), same status codes and messages, and the same save rules
  (CLAUDE.md "Chat pipeline" step 6).

## Non-goals

- Async SQLite. SQLCipher stays synchronous, and calls go through a thread pool.
- Changing the embedding, reminder or backup workers. They stay on their own threads.
- Proto changes, orchestrator changes, frontend changes.
- Fixing "a Stop between the last cancel check and the DB commit still saves" (a listed known
  defect). This work must not make it worse, but fixing it is separate.

## Anti-goals (a failure even if it works)

- Any blocking call on the event loop, such as SQLite, sync Gemini, or `count_tokens` via the
  sync client. One slow call would stall every stream.
- Cancelling partway through a database transaction or a tool write, leaving half-written state.
- Loosening the auth interceptor's default-deny rules.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Full `grpc.aio` server. Async servicer methods. Async Gemini (`client.aio`). `graph.astream` with async nodes. Database calls via `asyncio.to_thread`. | Cleanest end state, and one concurrency model for every RPC. The largest change: all 40 RPCs, the interceptor, the graph, tools, the checkpointer, `main.py` and their tests. |
| B | Keep the threaded server and run only the chat turn as an asyncio task. | Fixes both problems with far less change, but leaves two concurrency models. The user picked A. |
| C | Stay sync and only switch the call after tools to `generate_content_stream`. | Fixes streaming only, not Stop. It ships inside A as the first, separable step. |

## Design

### Server and lifecycle (`main.py`, `create_server`)

- `grpc.aio.server(interceptors=[AsyncAuthInterceptor()])`, run with `asyncio.run(main())`.
  `create_server` becomes async, or returns the server, which is started with `await server.start()`.
- SIGTERM goes through `loop.add_signal_handler`, which calls `await server.stop(grace=5)`. The
  shutdown order stays the same: stop the server, stop the workers, then take the final backup.
- **Concurrency limit:** keep `max_concurrent_streams=40`, enforced by a non-blocking check on an
  `asyncio.Semaphore` (`locked()`, then `acquire`). It still answers `RESOURCE_EXHAUSTED`
  "Too many active chat streams." The 50-thread pool goes away.
- **Thread pool for database work:** set the loop's default executor to
  `ThreadPoolExecutor(max_workers=32)` (my call). Its size limits concurrent SQLite calls, not
  streams.

### Servicer (`chat_service.py`)

- Every RPC becomes `async def`. Unary handlers wrap their database calls in
  `await asyncio.to_thread(db.fn, ...)`. Where a handler does several database steps, one
  `to_thread` wraps the whole synchronous block (one helper function per handler), so a
  transaction never crosses an `await`.
- `context.abort(...)` becomes `await context.abort(...)`. The `_abort_invalid` and
  `INVALID_ARGUMENT`/`NOT_FOUND` mapping are unchanged.
- **`StreamMessage`** becomes an async generator:
  - Validation and history loading run in `to_thread`, as today.
  - The turn runs as `async for kind, *payload in run_turn_async(...)`, yielding the same
    `ChatEvent`s.
  - **Stop:** when the client cancels, gRPC cancels the handler's task. That raises
    `asyncio.CancelledError` at the current `await`, which aborts the in-flight httpx request to
    Gemini. Treat `CancelledError` exactly as `GeneratorExit` is treated today: save nothing
    (the orchestrator saves the partial text), log "cancelled", and re-raise.
  - **Saving after generation** (`replace_edited_turn`, `save_conversation`, etc.) runs in
    `asyncio.shield(asyncio.to_thread(...))`. A cancel that arrives during the commit cannot
    tear down the write halfway, which matches today's behaviour (see the known defect).
  - **Turn deadline (180 s):** enforce with `asyncio.timeout(TURN_TIMEOUT_SECONDS)` around the
    turn, in addition to `TurnControl.checkpoint()`. The result maps to the same error event as
    today's `TurnTimedOut`.

### Auth interceptor (`auth_interceptor.py`)

- New `grpc.aio.ServerInterceptor` with the same rules:
  - default-deny
  - public methods: Register, Login, Logout, ValidateSession
  - refuses client and bidirectional streaming with `UNIMPLEMENTED`
  - sets `_current_user` and the trace context
- The session lookup runs as `await asyncio.to_thread(db.get_session_user, token)`.
- Wrap unary-unary handlers with an `async def`, and unary-stream handlers with an async
  generator. Because the `ContextVar` is set inside the handler coroutine, it flows to
  `current_user_id()` and to tasks created from it.

### Gemini client

- `main.py` creates one `genai.Client` with the existing `build_http_options()` (60 s timeout,
  2 attempts on 503). The service passes `client.aio` for model calls and keeps the sync client
  for code that already runs in threads: query embeddings inside tools, and the workers.
  In `app_context`, `gemini_client` stays the sync client (tools read it inside their thread),
  and a new key, `gemini_aio`, holds `client.aio` for nodes.
- `bounded_contents_sync` keeps its logic, but `count_tokens` must not block the loop. Add an
  async twin, `bounded_contents_async`, that uses `client.aio.models.count_tokens`.
  `build_initial_contents` becomes async.

### Agent graph (`gemini/agent/*`, `gemini/runner.py`)

- **Nodes become async.**
  - `_agent_step` uses `await client.aio.models.generate_content_stream(...)` for **every**
    call, including the one after tools. This fixes the streaming gap.
  - Text from a later call streams as `chunk` events. Its first chunk gets the `"\n\n"`
    separator when earlier text was emitted, so the joined text equals today's `final` text.
  - The `final` event kind is no longer produced by nodes. The servicer still accepts it, for
    compatibility in tests.
  - `router_node` streams through the async client as well.
- **`_content_from_stream`** becomes `async def`, consuming `async for chunk in stream`.
  `_final_text`, `_incomplete_note`, and the confirmation-prompt and finish-reason logic move
  into the streaming path, so a later call keeps its "cut off" / "stopped early" notes and the
  confirmation flow.
- **`run_turn_async`** replaces `run_turn` for the app. It uses
  `graph.astream(..., stream_mode="custom")`, with the same event mapping and the same
  `finally` (close the stream, then `keep_latest` checkpoint in `to_thread`).
  `gemini_chat.run_turn` is already unused, so leave it alone.
- **Tools.**
  - `_run_tools_sequentially` becomes async and calls `await tool_node.ainvoke(...)` once per
    call, keeping them in order.
  - The `StructuredTool` from `make_dispatch_tool` gets a `coroutine=` that runs
    `dispatch_tool_call` via `asyncio.to_thread`.
  - A tool that has started runs to completion even if Stop arrives: cancellation is only
    observed at the next `await`. `dispatch_tool_call` runs whole in the thread, and the cancel
    lands after it returns. This keeps today's guarantee that tool writes are whole and stay.
- **`TurnControl`.**
  - `cancelled` stays a `threading.Event`, because tool code in threads reads it. The servicer
    sets it in its `CancelledError` handler.
  - `checkpoint()` is unchanged.
- **Checkpointer** (`SqlCipherSaver`). LangGraph's async graph calls
  `aget_tuple`/`aput`/`aput_writes`/`alist`. Implement each as `await asyncio.to_thread(self.<sync>, ...)`.

### Tests

- Converted RPC tests drive a `grpc.aio` server inside the test's event loop. Use the
  `pytest-asyncio` plugin, a new dev dependency (my call).
- Existing behaviour tests keep their assertions; only how they call things changes.
- New tests:
  - **Stop aborts the in-flight call:** a fake async Gemini stream that awaits forever. Cancel
    the call, then assert the handler finishes within 1 s, the fake's request was cancelled, and
    nothing was saved.
  - **The call after tools streams:** a fake that yields 3 chunks after a tool call. Assert 3
    separate `chunk` events, with the `"\n\n"` separator on the first one.
  - **No blocking on the loop:** run a stream while a ping RPC is timed. Fail if the ping takes
    over 200 ms, using a fake database call that sleeps 0.5 s in a thread.
  - **Tool write completes despite Stop:** cancel during a slow fake tool. The tool's write is
    present, and no further model call happens.
  - **Interceptor parity:** the same default-deny and streaming-refusal cases on the async
    interceptor.

## Delivery order

Each step ships green on its own:

1. Stream the call after tools on the current sync code (approach C).
2. Async Gemini, graph and tools, with `run_turn_async`, temporarily driven from the sync
   server by `asyncio.run` per stream. This proves the agent path.
3. The `grpc.aio` server, the async interceptor and async unary RPCs. `StreamMessage` switches to
   real task cancellation. Remove the temporary bridge.
4. Update the docs: CLAUDE.md "Chat pipeline", "Agent" (the streaming limitation goes away) and
   the Stop note under "Saving".

## Left to the builder

- How handlers are grouped into `to_thread` helpers.
- The exact pytest-asyncio fixture layout.
- Whether `create_server` returns a started server or an unstarted one.

## Calls I made (not discussed)

- The database pool is 32 threads, and the stream limit stays 40.
- A tool that has already started finishes even after Stop (no half-written state).
- Saving after generation is shielded from cancellation.
- The sync client stays for tools and workers, and `client.aio` is used for model calls.
- `pytest-asyncio` is added as a dev dependency.
- The work is delivered in four steps, with streaming after tools shipped first.
