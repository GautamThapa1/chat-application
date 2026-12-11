# Plan 1 of 3: Auth Service and LLM Library

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename `backend/service/` to `backend/chat/`, move the LLM agent into a library
(`backend/llm/`), move sign-in into its own auth service, and have the orchestrator authenticate
every request so services trust only the orchestrator. Behavior stays the same.

**Where this leads (all three plans):**
- The orchestrator is the only process that talks to anything outside: Gemini, Tavily, Web Push
  and S3. It runs the LLM library.
- Three services sit on an internal network with no internet access and never call each other:
  - **auth:** users, passwords, sessions;
  - **chat:** conversations, messages, replies;
  - **records:** everything the user saves, and the rules for extracting and checking it.

| Plan | What it does |
|---|---|
| **1 (this one)** | Rename; the LLM library; the auth service; the orchestrator authenticates and passes a trusted identity |
| 2: [records service](2026-12-11-records-service.md) | Notes, tasks, memories, journal, trackers and books move to records, with the extraction rules, confirmation by interrupt, books behind a switch, and a proven round trip |
| 3: [orchestrator is the only outside caller](2026-12-11-orchestrator-outside-calls.md) | Turns run in the orchestrator; chat keeps only the conversation; embeddings, reminders, web search and backups move to the orchestrator; services lose network access |

In this plan the chat service still runs the LLM library. Plan 3 moves it.

**Architecture after this plan:**
- **Auth service** (`backend/auth/`, :50053, `auth.proto`, `AUTH_DB_PATH`): users, password
  hashes, sessions and timezones.
- **Chat service** (`backend/chat/`, :50051, `chat.proto`, `DB_PATH`): everything else, as
  today.
- **The orchestrator authenticates each request once.**
  - It calls `AuthService.AuthenticateSession`, which moves the idle end as any authenticated RPC
    does today.
  - It then calls the service with `x-internal-token`, `x-user-id` and `x-user-tz`.
  - Services check the internal token and take the user from the metadata. They never see a
    session token.
- **Libraries:**
  - `backend/llm/` (agent, Gemini adapter, prompts, tools, embeddings; data only through
    `ports.py`)
  - `backend/internal_auth.py` (`InternalInterceptor` and the identity ContextVar)
  - `backend/sqlcipher.py` (connection helper)

**Tech Stack:** Python 3.12, grpc.aio, SQLCipher, LangGraph, google-genai, FastAPI.

**Spec:** the user's design of 2026-12-11. The orchestrator is the only process that calls
outside APIs. Auth, chat and records are services, each with its own database. Chat handles
chatting and replies; records extracts and saves information. The LLM is a library, not a
service.

**Diagrams:** `docs/records-service-architecture.svg` (the end state) and
[2026-12-11-records-service-diagrams.html](2026-12-11-records-service-diagrams.html).

---

## Layout

```text
backend/
  auth/            SERVICE: main.py, server.py, servicer.py (AuthService), store.py (users,
                   sessions, passwords, timezones)
  chat/            SERVICE (was service/), plus llm_data.py (implements backend/llm/ports.py) and
                   local_users.py (user ids and timezones, for chat's foreign keys and workers)
  llm/             LIBRARY: the agent (was service/gemini/*, gemini_chat.py, turn_control.py,
                   web_search.py, web_weather.py, journal_*.py, tracker_tools.py, prompts/,
                   backend/embeddings.py) and ports.py
  internal_auth.py LIBRARY: InternalInterceptor, current_user_id(), current_timezone()
  sqlcipher.py     LIBRARY: connect(path), today's key derivation and caching
  orchestrator/    authenticates with auth, then calls chat with the internal identity
```

### Who may import whom (`tests/test_layout.py`)

| Package | May import from `backend` |
|---|---|
| `backend.llm`, `backend.sqlcipher` | nothing |
| `backend.internal_auth` | nothing |
| `backend.auth` | `backend.sqlcipher`, `backend.internal_auth`, `backend.generated` |
| `backend.chat` | `backend.llm`, `backend.sqlcipher`, `backend.internal_auth`, `backend.generated` |
| `backend.orchestrator` | `backend.generated` (plan 3 adds `backend.llm`) |

### Auth's contract (`auth.proto`, `package auth; service AuthService`)

| RPC | Access | Behavior |
|---|---|---|
| `Register(username, password) → user_id` | public | today's rules and messages |
| `Login(username, password) → session_token, user_id` | public | purges expired sessions only |
| `Logout(session_token)` | public | |
| `ValidateSession(session_token) → valid, user_id, username` | public | checks only (each socket frame, `/api/me`) |
| `AuthenticateSession(session_token) → user_id, timezone` | internal | moves the idle end at most once a minute |
| `SetUserTimezone(user_id, timezone)` | internal | |

## Global Constraints

- The browser sees no change: same routes, cookies, status codes, and the 15-minute idle and
  7-day limits (`SESSION_TTL_SECONDS` and `SESSION_MAX_LIFETIME_SECONDS`, now read by auth).
- `git mv` for every move; a move and its import fixes are one commit.
- Services are default-deny. Every RPC except auth's four public ones needs `x-internal-token`
  equal to `INTERNAL_SERVICE_TOKEN` (`hmac.compare_digest`). Any RPC that uses a user needs a
  positive `x-user-id`. Only the orchestrator holds the token.
- New settings, each in its reader, `compose.yaml`, `render.yaml`, README and `CLAUDE.md`:
  - `AUTH_DB_PATH` (`/data/auth.db`)
  - `AUTH_BIND` and `AUTH_TARGET` (`127.0.0.1:50053`)
  - `INTERNAL_SERVICE_TOKEN` (secret, held by the orchestrator and every service)
- `deploy/start.sh` starts auth and chat and waits for both before the web app. If any process
  exits, the container exits. No service waits for another. Auth down means 503 and the user
  stays signed in.
- `make proto` builds every proto. Never reuse a field number.
- Never log content, usernames, passwords or tokens.

## Review Focus

1. **The sign-in flow end to end** (register, login, cookie, `/api/me`, a chat message, logout,
   then 401). Task 4: `test_login_message_logout_round_trip`.
2. **Activity still extends the session, and only real activity does.** An HTTP call or a sent
   message moves the idle end through `AuthenticateSession`; socket frames and `/api/me` don't.
   Task 4: `test_requests_extend_and_frames_do_not`.
3. **A call that bypasses the orchestrator is refused.** No internal token means
   `UNAUTHENTICATED`; a wrong user id never reaches another user's data. Task 4:
   `test_chat_refuses_calls_without_the_internal_token`.
4. **Existing users after the migration** sign in with their old password and keep their chats
   and reminder timezones. Task 3: `test_migration_moves_users_and_sessions_and_keeps_chats`.
5. **Tools writing during a turn** behave the same through `ChatData`. Task 2: the existing
   `test_turn_creates.py`, `test_retried_writes.py`, `test_reply_changes.py` and
   `test_bulk_tasks.py` pass with only their imports changed.

---

### Task 1: Rename `backend/service/` to `backend/chat/`

**Files:** `git mv backend/service backend/chat` and `tests/service tests/chat`; imports in
code, tests and scripts; `Makefile`, `Dockerfile`, `compose.yaml`, `deploy/start.sh`,
`render.yaml`, `.github/workflows/ci.yml`, `CLAUDE.md`, `README.md`.

- [ ] Write the failing test `tests/test_layout.py::test_no_backend_service_package_remains`. It
  asserts no folder and no mention of the old path outside `docs/superpowers/plans/`.
- [ ] Run it: FAIL. Move and fix the paths.
- [ ] Run `DATABASE_KEY=test-key make test`, `cd frontend && npm test && npm run build`, and
  `docker compose up --build` (healthy): PASS.
- [ ] Commit: `refactor: rename backend/service to backend/chat`.

### Task 2: The LLM library

**Files:**
- Move to `backend/llm/`:
  - `backend/chat/gemini/*` (agent → `graph/`, tools → `tools/`)
  - `gemini_chat.py`, `turn_control.py`, `web_search.py`, `web_weather.py`, `journal_tools.py`,
    `tracker_tools.py`, `journal_replies.py`, `journal_dates.py`, `prompts/`
  - `backend/embeddings.py`
  - their tests
- Create: `backend/llm/ports.py`, `backend/llm/testing.py` (`FakeChatData`),
  `backend/chat/llm_data.py` (`ChatDataAdapter`)
- Stays in chat: `checkpoint_store.py`, passed in as `checkpointer`.

**Interfaces:**
- `ports.ChatData` (a `typing.Protocol`). Method names and arguments match today's chat
  functions:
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
  - journal and trackers: today's `journal.*` and `trackers.*` calls
  - Plan 2 moves the data methods to a `RecordsPort`.
- Errors defined in the library: `InvalidInput`, `IdempotencyConflict`, `TURN_KEY_PREFIX`.
  Chat's `db.InvalidInput` subclasses the library's.
- `runner.run_turn_async(..., data: ChatData, checkpointer, thread_id)`. The rest of the
  signature is today's.

- [ ] Write the failing tests:
  - `test_llm_imports_nothing_from_backend`
  - `test_chat_data_adapter_implements_every_port_method`
  - `test_a_turn_runs_on_fake_chat_data`
- [ ] Run them: FAIL. Move the files and route every data call through `data`.
- [ ] Run the full backend suite (with `test_turn_logging.py` and `test_request_trace.py`), the
  frontend tests and the build: PASS. Run `evaluate_routing.py --core --repeats 2` and
  `compare`: the same routes.
- [ ] Commit: `refactor(llm): the agent is a library`.

### Task 3: The auth service and the migration

**Files:**
- Create:
  - `backend/proto/auth.proto`
  - `backend/auth/` (`main.py`, `server.py`, `servicer.py`, `store.py`)
  - `backend/internal_auth.py`, `backend/sqlcipher.py`
  - `scripts/migrate_auth.py`
  - tests beside them
- Modify: `Makefile`, `Dockerfile`, `compose.yaml` (an `auth` service on the internal network),
  `render.yaml`, `deploy/start.sh`

**Interfaces:**
- `backend.auth.store`, moved from chat's `db.py` with the same behavior:
  - `register_user`, `authenticate`, `hash_password`, `verify_password`
  - `create_session` (purges sessions only)
  - `get_session_user` (moves the idle end), `get_session_identity`, `delete_session`
  - `get_user_timezone`, `set_user_timezone`
- `backend.internal_auth`:
  - `InternalInterceptor(public_methods: frozenset[str] = frozenset(), on_user=None)`
    - checks the internal token, then sets `current_user_id()` and `current_timezone()` from
      `x-user-id` and `x-user-tz`;
    - refuses client- and bidirectional-streaming RPCs;
    - keeps trace ids;
    - calls `on_user(user_id, timezone)` after each check.
- `scripts/migrate_auth.py --chat-db PATH --auth-db PATH`:
  - copies users (with their ids, hashes and timezones) and live sessions;
  - then sets chat's `username` to `user-<id>` and `password_hash` to `''`, and empties chat's
    sessions;
  - refuses a second run, and runs auth's transaction first.

- [ ] Write the failing tests:
  - `test_register_login_validate_logout`
  - `test_authenticate_session_needs_the_internal_token`
  - `test_authenticate_moves_idle_end_once_a_minute`
  - `test_validate_session_does_not_move_the_idle_end`
  - `test_internal_interceptor_default_denies_and_refuses_streaming`
  - `test_migration_moves_users_and_sessions_and_keeps_chats`
  - `test_migration_refuses_a_second_run`
- [ ] Run them: FAIL. Implement, run `make proto`, run them: PASS.
  `docker compose up --build`: three healthy containers.
- [ ] Commit: `feat(auth): auth is its own service with its own database`.

### Task 4: The orchestrator authenticates; chat trusts the internal identity

**Files:**
- Create: `backend/chat/local_users.py`, `backend/orchestrator/identity.py`
- Modify:
  - `backend/chat/main.py` (`InternalInterceptor(on_user=local_users.ensure)`; an hourly purge of
    confirmations, idempotency records and attachments, which login used to do)
  - `backend/chat/db.py` (auth functions and the sessions DDL leave; the `users` table stays as
    the local list)
  - `backend/chat/chat_service.py` (auth RPCs leave)
  - `backend/proto/chat.proto` (those RPCs and messages are deleted)
  - the orchestrator: `auth.py` (calls `AuthService`), `grpc_session.py` (`SessionStub` becomes
    `ServiceStub`: authenticate once, then add the internal metadata), `websocket.py` (frames use
    `ValidateSession`; a message authenticates once), `main.py` (an auth channel)
- Delete: `backend/chat/auth_interceptor.py`

**Interfaces:**
- `backend.orchestrator.identity.authenticate(request_or_socket) -> Identity(user_id: int,
  timezone: str)`: one `AuthenticateSession` call. `UNAUTHENTICATED` becomes 401 and
  `UNAVAILABLE` becomes 503.
- `ServiceStub(stub, identity)`: adds `x-internal-token`, `x-user-id`, `x-user-tz` and
  `x-trace-id`.
- `local_users.ensure(user_id: int, timezone: str) -> None`: inserts or refreshes the row, at
  most one write per user per minute.

- [ ] Write the failing tests:
  - `test_login_message_logout_round_trip` (real auth and chat servers, the app through
    `httpx.AsyncClient`)
  - `test_requests_extend_and_frames_do_not`
  - `test_chat_refuses_calls_without_the_internal_token`
  - `test_chat_with_auth_down_is_503_then_recovers`
  - `test_a_new_user_from_auth_can_save_a_note`
- [ ] Run them: FAIL. Switch the code over.
- [ ] Run the full backend suite, the frontend tests and the build: PASS. Sign in, chat and sign
  out in the browser on `docker compose up --build`.
- [ ] Commit: `refactor: the orchestrator authenticates; services trust its identity`.

### Task 5: Layout rules and docs

- [ ] `tests/test_layout.py::test_packages_import_only_what_the_table_allows` (the table as
  data): PASS.
- [ ] `CLAUDE.md`:
  - Architecture
  - paths
  - Configuration
  - Invariants: "Each service alone touches its own database. Services trust only the
    orchestrator's internal token and identity; they never see session tokens."
  - the session row of the cross-layer table
- [ ] `README.md`.
- [ ] Commit: `docs: auth service, LLM library, internal identity`.
