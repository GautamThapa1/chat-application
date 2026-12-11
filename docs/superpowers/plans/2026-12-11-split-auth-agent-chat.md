# Split Auth, Agent and Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give auth and the LLM agent their own packages, as peers of chat, and rename
`backend/service/` to `backend/chat/`, with no change in behavior.

**Architecture:** One Python process (still deployed as `service`, :50051) hosts three peer
packages:
- `backend/auth/` owns users, sessions, passwords and timezones, and serves the new
  `AuthService` (`auth.proto`).
- `backend/chat/` owns conversations, messages, notes, tasks, memories, attachments and the
  workers, and serves `ChatService`.
- `backend/agent/` owns the LangGraph agent, Gemini, tools, prompts and checkpoints. It serves
  nothing itself.

They talk through narrow facades (`backend/auth/api.py`, `backend/chat/api.py`), and a boundary
test enforces which may import which. The database file stays shared for now. Only
`backend/auth/store.py` runs SQL on `users` and `sessions`, and only `backend/agent/
checkpoint_store.py` on `agent_checkpoints`.

**Tech Stack:** Python 3.12, grpc.aio, SQLCipher, LangGraph, FastAPI.

**Spec:** the user's request of 2026-12-11: auth and the LLM are independent of chat and get
their own folders, with the rename. This plan comes before
[2026-12-11-records-service.md](2026-12-11-records-service.md), which builds on its layout.

**Diagrams:** `docs/records-service-architecture.svg` (the target layout, with records) and
[2026-12-11-records-service-diagrams.html](2026-12-11-records-service-diagrams.html).

---

## Layout

```text
backend/
  auth/        store.py (users, sessions, passwords, timezone), interceptor.py (was
               service/auth_interceptor.py), servicer.py (AuthService), api.py (in-process facade)
  agent/       runner.py, adapter.py, client.py, config.py, flow.py, usage.py, schemas.py,
               fake_async.py              (were service/gemini/*)
               graph/                     (was service/gemini/agent/*)
               tools/                     (was service/gemini/tools/*)
               gemini_chat.py, turn_control.py, checkpoint_store.py, web_search.py,
               web_weather.py, journal_tools.py, tracker_tools.py, journal_replies.py,
               journal_dates.py           (were service/*)
               prompts/                   (was service/prompts/)
  chat/        everything else from service/: main.py, chat_service.py, db.py, text_items.py,
               memory_store.py, journal.py, trackers.py, tracker_units.py, clear_cards.py,
               attachments.py, workers, grpc_test_support.py; api.py (new facade for the agent)
  orchestrator/  unchanged folder; calls AuthService and ChatService
  proto/       chat.proto, auth.proto (new)
  sqlcipher.py the SQLCipher connection and per-file key derivation (was in chat/db.py's
               get_connection); shared by auth, chat, agent and, later, the records service
```

### Who may import whom (the boundary test)

| Package | May import |
|---|---|
| `backend.auth` | `backend.sqlcipher`, `backend.generated`, `shared_common`. Nothing from chat or agent |
| `backend.chat` | `backend.auth.api`, `backend.auth.interceptor` (the `current_user_id` ContextVar), `backend.agent.runner` (to run a turn), `backend.agent.checkpoint_store` (to forget threads on deletes) |
| `backend.agent` | `backend.chat.api`, `backend.auth.api`, `backend.embeddings`, `backend.sqlcipher` (checkpoint store), `backend.generated`, `shared_common` |
| `backend.orchestrator` | `backend.generated` and itself only (unchanged rule) |

### Behavior that moves

- Login purges only expired sessions (`auth.store`). The chat purges that ran at login
  (expired confirmations, idempotency records older than 7 days, stale and unsent attachments)
  now run in chat at startup, on upload as today, and in a new hourly task in
  `backend/chat/main.py` (`PURGE_INTERVAL_SECONDS = 3600`).
- Log lines keep their format, but logger names change (`backend.service.db` →
  `backend.chat.db`, and so on). JSON-log consumers that filter by logger must be updated
  (none in this repo).
- The orchestrator calls `AuthService` for register, login, logout, validate and timezone. Every
  other RPC still goes to `ChatService` on the same channel and port.

## Global Constraints

- No behavior change other than "Behavior that moves". The full backend suite, the frontend
  tests and the build pass after every task.
- `git mv` for every move, so history follows the files. A move and its import fixes are one
  commit.
- The process, compose service and Render settings keep the name `service`; `GRPC_BIND`,
  `GRPC_TARGET` and port 50051 are unchanged. Only module paths change (`python -m
  backend.chat.main`).
- `backend/generated/` is generated only: `make proto` builds `chat.proto` and `auth.proto`, and
  CI's stale check covers both.
- Never reuse a proto field number. The RPCs and messages leaving `chat.proto` are deleted, and
  any field numbers freed inside a kept message are `reserved`.
- `CLAUDE.md`, README and the path tables are updated in the task that moves the paths.

## Review Focus

1. **A session check from a moved interceptor** must still move the idle end at most once a
   minute and refuse client- and bidirectional-streaming RPCs. Task 2:
   `test_interceptor_moves_idle_end_once_a_minute` and `test_streaming_requests_refused` (ported).
2. **The orchestrator's sign-in flow end to end** (register, login, cookie, `/api/me`, logout)
   over the new `AuthService`. Task 2: `test_login_cookie_me_logout_round_trip`.
3. **Old purge-at-login cases** still purge once login no longer does: an expired confirmation
   is gone after startup or the hourly purge. Task 2: `test_hourly_purge_drops_expired_confirmations`.
4. **Logging rules** still hold after the moves: the marker tests (`test_turn_logging.py`,
   `test_request_trace.py`) run against the new paths, with no skipped cases. Task 3: run them
   explicitly.
5. **Docker and Render start** the renamed module. Task 1: `docker compose up --build` reaches
   healthy, and `deploy/start.sh` runs `backend.chat.main`.

---

### Task 1: Rename `backend/service/` to `backend/chat/`

**Files:**
- Move: `backend/service/` → `backend/chat/` (`git mv`), `tests/service/` → `tests/chat/`
- Modify: every `backend.service` import (code, tests, scripts), `Makefile` (`service` target
  runs `python -m backend.chat.main`), `Dockerfile` (`COPY backend/chat`), `compose.yaml`
  (`command`), `deploy/start.sh`, `render.yaml` comments, `.github/workflows/ci.yml` paths if
  any, `CLAUDE.md` and `README.md` paths

**Interfaces:**
- Produces: `backend.chat.*` with the same module names as `backend.service.*` had.

- [ ] Write the failing test `tests/test_layout.py::test_no_backend_service_package_remains`
  (asserts `backend/service` does not exist and no file under `backend/`, `tests/` or `scripts/`
  mentions `backend.service` or `backend/service`).
- [ ] Run `DATABASE_KEY=test-key uv run pytest tests/test_layout.py -q`: FAIL.
- [ ] `git mv`, then replace `backend.service` → `backend.chat` and `backend/service` →
  `backend/chat` in every tracked text file except `docs/superpowers/plans/` (history).
- [ ] Run `DATABASE_KEY=test-key make test`, `cd frontend && npm test && npm run build`, then
  `docker compose up --build`: all pass and both services are healthy.
- [ ] Commit: `refactor: rename backend/service to backend/chat`.

### Task 2: Auth in `backend/auth/`, served as `AuthService`

**Files:**
- Create: `backend/proto/auth.proto`, `backend/auth/__init__.py`, `backend/auth/store.py`,
  `backend/auth/servicer.py`, `backend/auth/api.py`, `backend/sqlcipher.py` (the connection and
  key derivation moved out of `backend/chat/db.py`; `db.get_connection` becomes a thin call to
  `sqlcipher.connect(DB_PATH)`)
- Move: `backend/chat/auth_interceptor.py` → `backend/auth/interceptor.py`;
  `backend/chat/test_sessions.py` and `backend/chat/test_interceptor.py` → `backend/auth/`
- Modify: `backend/chat/db.py` (remove `hash_password`, `verify_password`, `register_user`,
  `authenticate`, `create_session`, `get_session_user`, `get_session_identity`,
  `delete_session`, `get_user_timezone`, `set_user_timezone` and the `users`/`sessions` table
  DDL; `init_db` calls `auth.store.create_tables(conn)` first; `_purge_expired` no longer
  touches sessions), `backend/chat/chat_service.py` (remove the moved RPCs and `_login`),
  `backend/chat/main.py` (register `AuthServicer` on the same server; hourly purge task),
  `backend/proto/chat.proto` (remove `Register`, `Login`, `Logout`, `ValidateSession`,
  `SetUserTimezone` and their messages), `Makefile` (`proto` builds `auth.proto`, with the same
  import rewrite), `backend/orchestrator/auth.py`, `backend/orchestrator/grpc_session.py`,
  `backend/orchestrator/websocket.py` and `backend/orchestrator/main.py` (an `auth_stub` on the
  same channel)

**Interfaces:**
- `auth.proto`, `package auth; service AuthService`:
  - `Register(RegisterRequest) returns (RegisterResponse)`
  - `Login(LoginRequest) returns (LoginResponse)`
  - `Logout(LogoutRequest) returns (LogoutResponse)`
  - `ValidateSession(ValidateSessionRequest) returns (ValidateSessionResponse)`
  - `SetUserTimezone(SetUserTimezoneRequest) returns (SetUserTimezoneResponse)`
  - The messages are copied from `chat.proto` with the same fields, so the orchestrator changes
    only its stub and module (`auth_pb2`).
- `backend.auth.interceptor.PUBLIC_METHODS` = `/auth.AuthService/Register`, `/Login`,
  `/Logout`, `/ValidateSession`. Every `/chat.ChatService/*` method still needs a session.
- `backend.auth.api`: `current_user_id() -> int`, `user_timezone(user_id: int) -> str`,
  `session_user(token: str) -> int | None`. Chat and agent call only these.
- `backend.auth.store.create_tables(conn) -> None`, `purge_expired_sessions(conn) -> None`.
- `backend.sqlcipher.connect(path: str) -> sqlite3.Connection`: the same key derivation and
  caching per process and file as today's `get_connection`.
- `backend.chat.main.PURGE_INTERVAL_SECONDS = 3600`; `backend.chat.db.purge_expired() -> None`
  (confirmations, idempotency, attachments).

- [ ] Write the failing tests (`backend/auth/test_auth_service.py`, over a real `grpc.aio`
  server):
  - `test_register_login_validate_logout`
  - `test_auth_rpcs_are_public_and_chat_rpcs_are_not`
  - `test_login_purges_only_sessions`
  - `test_hourly_purge_drops_expired_confirmations`
  - Orchestrator: `tests/orchestrator/test_auth_routes.py::test_login_cookie_me_logout_round_trip`
  - Ported: `test_interceptor_moves_idle_end_once_a_minute`, `test_streaming_requests_refused`
- [ ] Run them: FAIL.
- [ ] Move the code, add the proto, run `make proto`, and switch the orchestrator's stubs.
- [ ] Run the full backend suite, the frontend tests and the build: PASS.
- [ ] Commit: `refactor(auth): auth is its own package and AuthService`.

### Task 3: The agent in `backend/agent/`, reaching chat only through `backend/chat/api.py`

**Files:**
- Move (`git mv`): `backend/chat/gemini/*` → `backend/agent/`, `backend/chat/gemini/agent/*` →
  `backend/agent/graph/`, `backend/chat/gemini/tools/*` → `backend/agent/tools/`, and
  `gemini_chat.py`, `turn_control.py`, `checkpoint_store.py`, `web_search.py`, `web_weather.py`,
  `journal_tools.py`, `tracker_tools.py`, `journal_replies.py`, `journal_dates.py` and
  `prompts/` from `backend/chat/` → `backend/agent/`. The tests of moved modules move beside
  them.
- Create: `backend/chat/api.py`
- Modify: every agent module's imports (to `backend.chat.api` and `backend.auth.api` only),
  `backend/chat/chat_service.py` (imports `backend.agent.runner`), `backend/chat/db.py`
  (`init_db` calls `agent.checkpoint_store.create_tables(conn)`; the `agent_checkpoints` DDL
  moves there), `backend/chat/main.py` (the prompt path check reads
  `backend/agent/prompts/system_prompt.txt`), `Dockerfile` (`COPY backend/agent`,
  `backend/auth`, `backend/sqlcipher.py`)

**Interfaces:**
- `backend.chat.api` re-exports exactly what the agent uses today, by its current name:
  - errors: `InvalidInput`, `IdempotencyConflict`, `TURN_KEY_PREFIX`
  - notes: `save_note_idempotent`, `update_note_idempotent`, `search_notes`,
    `search_notes_hybrid`
  - memories: `save_memory_idempotent`, `update_memory_idempotent`, `search_memories`,
    `search_memories_hybrid`, `list_memories`, `NOTE`, `MEMORY`, `title_of`, `save_request`
  - tasks: `create_task_idempotent`, `create_task_request`, `update_task_deadline_idempotent`,
    `complete_task_idempotent`, `get_tasks`, `task_title`, `open_task_title`
  - turn creates: `run_turn_create`, `turn_seed`
  - web quota: `reserve_web_search`
  - cards: `clear_cards_request`, `clear_cards_confirm`, `clear_cards_append`
  - journal and trackers (until the records plan moves them): the `journal.*`,
    `trackers.*` and `tracker_units.*` names the agent calls today
- No agent module imports `backend.chat` except `backend.chat.api`.

- [ ] Write the failing boundary test `tests/test_layout.py::test_packages_import_only_what_the_table_allows`
  (AST scan; the rules are the table above, written as data in the test).
- [ ] Run it: FAIL (the agent still lives in chat).
- [ ] Move the files, write `api.py`, and fix the imports.
- [ ] Run the full backend suite, explicitly including `test_turn_logging.py` and
  `test_request_trace.py`: PASS. Then run the frontend tests and the build.
- [ ] Run `uv run python scripts/evaluate_routing.py run --label split --core --repeats 2` and
  `compare` with the last saved run: the same routes (the prompts moved but did not change).
- [ ] Commit: `refactor(agent): the LLM agent is its own package`.

### Task 4: Docs and the architecture diagram

**Files:**
- Modify: `CLAUDE.md` (Architecture diagram, path table, Agent paths, Invariants: "Only
  `backend/auth/store.py` touches users and sessions; the agent reaches chat data only through
  `backend/chat/api.py`", Commands, "Behavior that moves"), `README.md`
- Diagrams: `docs/records-service-architecture.svg` already shows this layout. Re-render the
  PNGs when the converter is allowed.

- [ ] Update the docs, then run `uv run pytest tests/test_layout.py -q`: PASS.
- [ ] Commit: `docs: auth, agent and chat packages`.
