# Auth and LLM Libraries Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename `backend/service/` to `backend/chat/`, and take auth and the LLM agent out of it
into two libraries, `backend/auth/` and `backend/llm/`, with no change in behavior.

**Architecture:** There are two kinds of thing.
- **Services** are processes with a port, a contract and a database. After this plan there is
  one, `backend/chat/` (deployed as `service`, :50051). The records plan adds the second.
- **Libraries** are folders that services import. They have no port, no proto, no database
  and no process:
  - `backend/auth/` holds password hashing, session token rules and a default-deny gRPC
    interceptor that asks its host how to look a session up.
  - `backend/llm/` holds the LangGraph agent, the Gemini adapter, prompts, tools, web search
    and embeddings. It reaches data only through interfaces (`backend/llm/ports.py`), which the
    service that runs it passes in.

Users and sessions stay in the chat DB, because chat owns them. The orchestrator is unchanged.

**Tech Stack:** Python 3.12, grpc.aio, SQLCipher, LangGraph, google-genai.

**Spec:** the user's design of 2026-12-11:
- two services only, chat and records, each with its own database;
- both reachable from the orchestrator, and they call each other when needed;
- auth and the LLM are not services but separate libraries.

This plan comes first. [2026-12-11-records-service.md](2026-12-11-records-service.md) builds on it.

**Diagrams:** `docs/records-service-architecture.svg` (the target, with records) and
[2026-12-11-records-service-diagrams.html](2026-12-11-records-service-diagrams.html).

---

## Layout

```text
backend/
  chat/          the chat service: main.py, chat_service.py, db.py (users and sessions tables
                 included), text_items.py, memory_store.py, journal.py, trackers.py,
                 tracker_units.py, clear_cards.py, attachments.py, workers,
                 checkpoint_store.py (the LangGraph saver, on the chat DB),
                 llm_data.py (new: implements backend/llm/ports.py on chat's data)
  auth/          library: passwords.py (hash_password, verify_password), sessions.py (token,
                 lifetimes, idle-move rule), identity.py (current_user_id ContextVar),
                 interceptor.py (SessionInterceptor)
  llm/           library: runner.py, adapter.py, client.py, config.py, flow.py, usage.py,
                 schemas.py, fake_async.py (were service/gemini/*); graph/ (was
                 service/gemini/agent/*); tools/ (was service/gemini/tools/*); gemini_chat.py,
                 turn_control.py, web_search.py, web_weather.py, journal_tools.py,
                 tracker_tools.py, journal_replies.py, journal_dates.py; embeddings.py (was
                 backend/embeddings.py); prompts/; ports.py (new)
  orchestrator/  unchanged
```

### Who may import whom (enforced by `tests/test_layout.py`)

| Package | May import from `backend` | Must not import |
|---|---|---|
| `backend.auth` | nothing | chat, llm, records, orchestrator |
| `backend.llm` | nothing | chat, auth, records, orchestrator |
| `backend.chat` | `backend.auth`, `backend.llm`, `backend.generated` | orchestrator (and records, added later) |
| `backend.orchestrator` | `backend.generated` | every other package (unchanged rule) |

Both libraries may also use `shared_common` and third-party packages.

### The LLM library's interfaces (`backend/llm/ports.py`)

These are `typing.Protocol` classes. Each method keeps the name and arguments of the chat
function it stands for today, so the move changes call sites, not behavior.

- `ChatData`:
  - notes: `save_note_idempotent`, `update_note_idempotent`, `search_notes`,
    `search_notes_hybrid`
  - memories: `save_memory_idempotent`, `update_memory_idempotent`, `search_memories`,
    `search_memories_hybrid`, `list_memories`, `title_of`, `save_request`
  - tasks: `create_task_idempotent`, `create_task_request`, `update_task_deadline_idempotent`,
    `complete_task_idempotent`, `get_tasks`, `task_title`, `open_task_title`
  - turn creates: `run_turn_create`, `turn_seed`
  - web quota: `reserve_web_search`
  - cards: `clear_card_request`, `clear_card_confirm`, `clear_card_append`
  - user: `user_timezone`
  - journal and trackers: the `journal.*` and `trackers.*` calls the tools make today (the
    records plan replaces these with `RecordsPort`)
- Errors: `backend.llm.ports.InvalidInput`, `IdempotencyConflict` and `TURN_KEY_PREFIX` are
  defined in the library. Chat's `db.InvalidInput` becomes a subclass, so existing
  `except db.InvalidInput` code still works.
- The runner signature: `backend.llm.runner.run_turn_async(message, gemini_client, gemini_aio,
  model, history, user_id, request_id, *, images, control, data: ChatData, checkpointer:
  BaseCheckpointSaver | None, thread_id: str | None)`. Chat passes `ChatDataAdapter()` and
  `SqlCipherSaver()`, and computes the thread id itself.

## Global Constraints

- No behavior change. The full backend suite, the frontend tests and the build pass after every
  task.
- Move every file with `git mv`, so history follows. A move and its import fixes go in one
  commit.
- The process, compose service and Render settings keep the name `service`. `GRPC_BIND`,
  `GRPC_TARGET` and :50051 don't change, and the orchestrator doesn't change. Only module paths
  change (`python -m backend.chat.main`).
- No proto changes in this plan.
- Logger names change with the paths (`backend.service.db` → `backend.chat.db`). The log
  format and the never-log-content rule are unchanged.
- `CLAUDE.md`, README and the path tables are updated in the task that moves the paths.

## Review Focus

1. **The session interceptor after its move** must still:
   - move the idle end at most once a minute;
   - refuse client- and bidirectional-streaming RPCs;
   - keep `Register`, `Login`, `Logout` and `ValidateSession` public.

   Task 2: the ported `test_interceptor.py`, run against `SessionInterceptor` with a fake lookup
   and with chat's real one.
2. **A tool that writes during a turn** (note, task, memory, card) behaves the same through
   `ChatData`, including idempotent retries and Undo data. Task 3: the existing
   `test_turn_creates.py`, `test_retried_writes.py`, `test_reply_changes.py` and
   `test_bulk_tasks.py` pass unchanged apart from imports.
3. **Checkpoints** are still saved, pruned and forgotten on deletes now that the saver is passed
   in. Task 3: `test_checkpoint_*` and `test_deleting_a_note_drops_checkpoints` pass.
4. **Logging rules** hold after the moves. Task 3: `test_turn_logging.py` and
   `test_request_trace.py` run explicitly, with no skips.
5. **Docker and Render start** the renamed module. Task 1: `docker compose up --build` becomes
   healthy, and `deploy/start.sh` runs `backend.chat.main`.

---

### Task 1: Rename `backend/service/` to `backend/chat/`

**Files:**
- Move: `backend/service/` → `backend/chat/`, `tests/service/` → `tests/chat/` (`git mv`)
- Modify: every `backend.service` import (code, tests, scripts), `Makefile` (`service` target),
  `Dockerfile` (`COPY backend/chat`), `compose.yaml` (`command`), `deploy/start.sh`,
  `render.yaml` comments, `.github/workflows/ci.yml` paths, `CLAUDE.md`, `README.md`

**Interfaces:**
- Produces: `backend.chat.*`, with the same module names `backend.service.*` had.

- [ ] Write the failing test `tests/test_layout.py::test_no_backend_service_package_remains`. It
  asserts that `backend/service` doesn't exist, and that no tracked file outside
  `docs/superpowers/plans/` mentions `backend.service` or `backend/service`.
- [ ] Run `DATABASE_KEY=test-key uv run pytest tests/test_layout.py -q`: FAIL.
- [ ] `git mv`, then replace the old paths everywhere except `docs/superpowers/plans/`.
- [ ] Run `DATABASE_KEY=test-key make test`, `cd frontend && npm test && npm run build`, and
  `docker compose up --build`: everything passes and both containers are healthy.
- [ ] Commit: `refactor: rename backend/service to backend/chat`.

### Task 2: The auth library

**Files:**
- Create: `backend/auth/__init__.py`, `backend/auth/passwords.py`, `backend/auth/sessions.py`,
  `backend/auth/identity.py`
- Move: `backend/chat/auth_interceptor.py` → `backend/auth/interceptor.py`, generalized below;
  `backend/chat/test_interceptor.py` → `backend/auth/test_interceptor.py`
- Modify: `backend/chat/db.py` (`hash_password` and `verify_password` come from
  `auth.passwords`; `create_session` and `get_session_user` use `auth.sessions` for the token
  and expiry arithmetic; the SQL stays in chat), `backend/chat/main.py` (builds the
  interceptor), and every import of `current_user_id`

**Interfaces:**
- `backend.auth.passwords.hash_password(password: str) -> str` and
  `verify_password(password: str, stored: str) -> bool`, moved unchanged.
- `backend.auth.sessions`:
  - `SESSION_TTL_SECONDS = 15 * 60` and `SESSION_MAX_LIFETIME_SECONDS = 7 * 24 * 3600`,
    moved, with the same environment overrides
  - `new_token() -> str`, which is `secrets.token_urlsafe(32)`
  - `next_idle_end(now: int, current_end: int, hard_end: int) -> int | None`: the new end, or
    None when the end moved less than a minute ago (today's rule)
- `backend.auth.identity.current_user_id() -> int`, and `set_user(user_id: int) -> Token` /
  `reset(token)`.
- `backend.auth.interceptor.SessionInterceptor(lookup: Callable[[str], Awaitable[int | None]],
  public_methods: frozenset[str])`, a `grpc.aio.ServerInterceptor`.
  - The behavior is the same as today's `AuthInterceptor`: default-deny, trace ids, streaming
    RPCs refused, the session token read from the metadata key, and `lookup` called through
    `asyncio.to_thread` when it is sync.
  - Chat builds it with `lookup=db.get_session_user` and today's four public methods.

- [ ] Port the interceptor tests to a fake `lookup` and add:
  - `test_passwords_verify_their_own_hash`
  - `test_next_idle_end_moves_at_most_once_a_minute`
  - `test_next_idle_end_never_passes_the_hard_end`
  - `test_auth_imports_nothing_from_backend` (in `tests/test_layout.py`)
- [ ] Run them: FAIL.
- [ ] Move and generalize the code. The chat RPC tests (`test_sessions.py`, the stream tests)
  are unchanged.
- [ ] Run the full backend suite: PASS.
- [ ] Commit: `refactor(auth): auth is a library the chat service imports`.

### Task 3: The LLM library

**Files:**
- Move (`git mv`):
  - `backend/chat/gemini/*` → `backend/llm/`
  - `backend/chat/gemini/agent/*` → `backend/llm/graph/`
  - `backend/chat/gemini/tools/*` → `backend/llm/tools/`
  - `gemini_chat.py`, `turn_control.py`, `web_search.py`, `web_weather.py`, `journal_tools.py`,
    `tracker_tools.py`, `journal_replies.py`, `journal_dates.py` and `prompts/` →
    `backend/llm/`
  - `backend/embeddings.py` → `backend/llm/embeddings.py`
  - The tests of moved modules move beside them.
- Create: `backend/llm/ports.py`, `backend/chat/llm_data.py` (`ChatDataAdapter`, which
  implements `ChatData` by calling chat's `db`, `memory_store`, `text_items`, `clear_cards`,
  `journal` and `trackers`)
- Stays in chat: `checkpoint_store.py` (it is storage), passed in as `checkpointer`
- Modify:
  - every `db.*` / `memory_store.*` / `text_items.*` / `clear_cards.*` call in the moved code
    becomes a call on `data` (from `app_context["data"]`, set by the runner)
  - `backend/chat/chat_service.py` passes `data=ChatDataAdapter()`, the saver and the thread id
  - `backend/chat/main.py` checks `backend/llm/prompts/system_prompt.txt`
  - `scripts/*.py` imports
  - `Dockerfile` (`COPY backend/auth backend/llm`)

**Interfaces:**
- Consumes: Task 2's `backend.auth.identity` is **not** used by the library. The user id
  arrives as an argument, as it already does for `run_turn_async`.
- Produces: the `ports.py` protocols and the `run_turn_async` signature above.
  `backend.llm.fake_async` and a new `backend.llm.testing.FakeChatData` (an in-memory
  `ChatData`) for tests.

- [ ] Write the failing tests:
  - `tests/test_layout.py::test_llm_imports_nothing_from_backend`
  - `backend/llm/test_ports.py::test_chat_data_adapter_implements_every_port_method`, which
    checks `ChatDataAdapter` against `ChatData` with `typing.get_type_hints` and `inspect`
  - `backend/llm/test_ports.py::test_a_turn_runs_on_fake_chat_data` (a fake Gemini saves a note
    into `FakeChatData`, and the chat DB is untouched)
- [ ] Run them: FAIL.
- [ ] Move the files, write `ports.py` and `llm_data.py`, and route the calls through `data`.
- [ ] Run the full backend suite, explicitly including `test_turn_logging.py` and
  `test_request_trace.py`: PASS. Then run the frontend tests and the build.
- [ ] Run `uv run python scripts/evaluate_routing.py run --label libraries --core --repeats 2`
  and `compare` it with the last saved run. The routes must be the same, because the prompts
  moved but didn't change.
- [ ] Commit: `refactor(llm): the agent is a library the chat service runs`.

### Task 4: Layout rules and docs

**Files:**
- Modify: `tests/test_layout.py` (the table above as data, one AST scan), `CLAUDE.md`
  (Architecture, path table, Agent paths, Invariants: "Libraries have no port, no proto and no
  database; `backend/llm` reaches data only through `ports.py`; only the chat service runs SQL
  on users and sessions"), `README.md`

- [ ] Write `test_packages_import_only_what_the_table_allows` and run it: PASS. If it fails,
  fix the stray import, not the table.
- [ ] Commit: `docs: two kinds of package, services and libraries`.
