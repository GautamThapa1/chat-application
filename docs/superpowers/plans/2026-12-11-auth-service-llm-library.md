# Auth Service and LLM Library Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename `backend/service/` to `backend/chat/`, move the LLM agent into a library
(`backend/llm/`), and move sign-in into its own **auth service** with its own database. Chat
keeps behaving the same.

**Architecture:** There are two kinds of thing.
- **Services** are processes, each with a port, a contract and a database. After this plan
  there are two; the records plan adds the third:

  | Service | Folder | Port | Contract | Database |
  |---|---|---|---|---|
  | auth | `backend/auth/` | :50053 | `auth.proto` | `AUTH_DB_PATH`: users, passwords, sessions, timezones |
  | chat | `backend/chat/` | :50051 | `chat.proto` | `DB_PATH`: chats, notes, tasks, memories, files, checkpoints |
  | records (next plan) | `backend/records/` | :50052 | `records.proto` | `RECORDS_DB_PATH` |

- **Libraries** are folders that services import. They have no process, no port and no data:
  - `backend/llm/` is the LangGraph agent, the Gemini adapter, prompts, tools, web search and
    embeddings. It reaches data only through interfaces (`backend/llm/ports.py`) that the
    service running it passes in.
  - `backend/auth_client/` is the client side of auth: `AuthClient` and a default-deny
    `SessionInterceptor` that asks the auth service whose session a token is.
  - `backend/sqlcipher.py` is the shared SQLCipher connection helper.

The orchestrator calls auth directly for register, login, logout and session checks, and chat
as before for everything else.

**Tech Stack:** Python 3.12, grpc.aio, SQLCipher, LangGraph, google-genai, FastAPI.

**Spec:** the user's design of 2026-12-11:
- three services, auth, chat and records, each with its own database;
- all reachable from the orchestrator, and they call each other when needed;
- the LLM is a library, not a service.

This plan comes first. [2026-12-11-records-service.md](2026-12-11-records-service.md) builds on
it.

**Diagrams:** `docs/records-service-architecture.svg` (the target) and
[2026-12-11-records-service-diagrams.html](2026-12-11-records-service-diagrams.html).

---

## Layout

```text
backend/
  auth/          auth SERVICE: main.py, server.py, servicer.py (AuthService), store.py (users,
                 sessions, passwords, timezones; its own DB), interceptor.py (internal-token
                 check for AuthenticateSession)
  chat/          chat SERVICE (was service/): main.py, chat_service.py, db.py, text_items.py,
                 memory_store.py, journal.py, trackers.py, tracker_units.py, clear_cards.py,
                 attachments.py, workers, checkpoint_store.py, llm_data.py (new: implements
                 backend/llm/ports.py on chat's data), local_users.py (new: the local user list)
  llm/           LIBRARY: runner.py, adapter.py, client.py, config.py, flow.py, usage.py,
                 schemas.py, fake_async.py, testing.py; graph/; tools/; gemini_chat.py,
                 turn_control.py, web_search.py, web_weather.py, journal_tools.py,
                 tracker_tools.py, journal_replies.py, journal_dates.py, embeddings.py, prompts/,
                 ports.py
  auth_client/   LIBRARY: client.py (AuthClient), interceptor.py (SessionInterceptor),
                 identity.py (current_user ContextVar)
  sqlcipher.py   LIBRARY: connect(path) with today's key derivation and caching
  orchestrator/  calls auth (auth.proto) and chat (chat.proto)
  proto/         chat.proto, auth.proto (new)
```

### Who may import whom (enforced by `tests/test_layout.py`)

| Package | May import from `backend` |
|---|---|
| `backend.llm` | nothing |
| `backend.auth_client` | `backend.generated` |
| `backend.sqlcipher` | nothing |
| `backend.auth` (service) | `backend.sqlcipher`, `backend.generated` |
| `backend.chat` (service) | `backend.llm`, `backend.auth_client`, `backend.sqlcipher`, `backend.generated` |
| `backend.orchestrator` | `backend.generated` |

No service imports another service's code. Libraries may also use `shared_common` and
third-party packages.

### Auth's contract (`backend/proto/auth.proto`, `package auth; service AuthService`)

| RPC | Caller | Access | What it does |
|---|---|---|---|
| `Register(username, password) → user_id` | orchestrator | public | Today's rules and messages |
| `Login(username, password) → session_token, user_id` | orchestrator | public | Also purges expired sessions (only sessions) |
| `Logout(session_token)` | orchestrator | public | |
| `ValidateSession(session_token) → valid, user_id, username` | orchestrator (`/api/me`, each socket frame) | public | Checks only; does not move the idle end (today's `get_session_identity`) |
| `AuthenticateSession(session_token) → user_id, timezone` | chat, records | internal: `x-internal-token` | Moves the idle end at most once a minute (today's `get_session_user`) |
| `SetUserTimezone(timezone)` | orchestrator, with the session token | session | Today's `SetUserTimezone`, moved from chat |

The messages are copied from `chat.proto`, so the orchestrator changes only its stub and module.
`AUTH_INTERNAL_METHODS = {"/auth.AuthService/AuthenticateSession"}`.

### How chat keeps working without the users table's owner

- **Local user list.** Chat keeps its `users` table, because 12 chat tables have foreign keys to
  `users(user_id)` and rely on its cascades. Its rows become a local list: `user_id` and
  `timezone` only.
  - `local_users.ensure(user_id: int, timezone: str) -> None` inserts or refreshes the row from
    each `AuthenticateSession` answer.
  - The migration sets `username` to `user-<id>` and `password_hash` to `''` (both columns are
    NOT NULL and the username is UNIQUE).
- **Timezone reads stay local.** `db.get_user_timezone(user_id)` keeps reading chat's row. This
  matters for background code with no session, such as the reminder worker and `today_for`.
- **Session checks are remote.** Chat's interceptor is `auth_client.SessionInterceptor(lookup=
  AuthClient.authenticate_session, public_methods=frozenset())`. Every chat RPC needs a session,
  since register and login now live in auth.
- **Purges.** Login used to purge chat data too. Expired confirmations, idempotency records
  older than 7 days and stale or unsent attachments are now purged by chat at startup, on upload
  as today, and every hour (`PURGE_INTERVAL_SECONDS = 3600`).

## Global Constraints

- The browser sees no change. Same routes, cookies, status codes and session lifetimes:
  `SESSION_TTL_SECONDS` (15 min idle) and `SESSION_MAX_LIFETIME_SECONDS` (7 days) are now read
  by the auth service only.
- Move every file with `git mv`, so history follows. A move and its import fixes go in one
  commit.
- New settings, each in its reader, `compose.yaml`, `render.yaml`, README and `CLAUDE.md`:
  - `AUTH_DB_PATH` (default `/data/auth.db`)
  - `AUTH_BIND` (default `127.0.0.1:50053`)
  - `AUTH_TARGET` (chat, orchestrator and later records; default `127.0.0.1:50053`)
  - `INTERNAL_SERVICE_TOKEN` (secret, required by auth and every caller of
    `AuthenticateSession`)

  `DATABASE_KEY` keys every database; the key is derived per file.
- `deploy/start.sh` starts auth and chat and waits until both accept connections before the
  web app starts. If any process exits, the container exits. Neither service waits for the other
  at startup. A chat request while auth is down answers `UNAVAILABLE` (HTTP 503), never 401.
- `make proto` builds `chat.proto` and `auth.proto`. Never reuse a field number. The RPCs that
  leave `chat.proto` are deleted with their messages.
- Logger names change with the paths. The log format and the never-log-content rule are
  unchanged: no usernames or passwords, and session tokens never in logs.

## Review Focus

1. **The browser's sign-in flow end to end:** register, login, cookie, `/api/me`, a chat
   message, logout, and after logout a 401. Task 4:
   `tests/orchestrator/test_auth_routes.py::test_login_message_logout_round_trip` (real auth and
   chat servers on random ports).
2. **The idle limit still works across services.** An RPC to chat moves the idle end through
   auth at most once a minute, and `/api/me` and socket frames never move it. Task 3:
   `test_authenticate_moves_idle_end_once_a_minute`; Task 4:
   `test_socket_frames_do_not_extend_the_session`.
3. **Auth down:** a chat RPC answers 503 and the user stays signed in; once auth is back, the
   same cookie works. Task 4: `test_chat_with_auth_down_is_503_then_recovers`.
4. **Existing users after the migration** can sign in with their old password, keep their
   chats, and their reminders fire in their own timezone. Task 3:
   `test_migration_moves_users_and_sessions_and_keeps_chats`.
5. **A tool that writes during a turn** behaves the same through `ChatData`, including retries
   and Undo data. Task 2: `test_turn_creates.py`, `test_retried_writes.py`,
   `test_reply_changes.py` and `test_bulk_tasks.py` pass, with only their imports changed.

---

### Task 1: Rename `backend/service/` to `backend/chat/`

**Files:**
- Move: `backend/service/` → `backend/chat/`, `tests/service/` → `tests/chat/` (`git mv`)
- Modify: every `backend.service` import (code, tests, scripts), `Makefile`, `Dockerfile`,
  `compose.yaml`, `deploy/start.sh`, `render.yaml` comments, `.github/workflows/ci.yml`,
  `CLAUDE.md`, `README.md`

**Interfaces:**
- Produces: `backend.chat.*`, with the same module names `backend.service.*` had. The compose
  service and Render keep the name `service`.

- [ ] Write the failing test `tests/test_layout.py::test_no_backend_service_package_remains`. It
  asserts no `backend/service` folder and no mention of the old path outside
  `docs/superpowers/plans/`.
- [ ] Run `DATABASE_KEY=test-key uv run pytest tests/test_layout.py -q`: FAIL.
- [ ] `git mv`, then replace the paths.
- [ ] Run `DATABASE_KEY=test-key make test`, `cd frontend && npm test && npm run build`, and
  `docker compose up --build` (healthy): PASS.
- [ ] Commit: `refactor: rename backend/service to backend/chat`.

### Task 2: The LLM library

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
- Create: `backend/llm/ports.py`, `backend/llm/testing.py` (`FakeChatData`, in memory),
  `backend/chat/llm_data.py` (`ChatDataAdapter`)
- Stays in chat: `checkpoint_store.py` (storage), passed in as `checkpointer`
- Modify:
  - every `db.*` / `memory_store.*` / `text_items.*` / `clear_cards.*` call in the moved code
    becomes a call on `data` (`app_context["data"]`)
  - `chat_service.py` passes `data=ChatDataAdapter()`, the saver and the thread id
  - `main.py` checks `backend/llm/prompts/system_prompt.txt`
  - `scripts/*.py`
  - `Dockerfile`

**Interfaces:**
- `backend/llm/ports.py`, as `typing.Protocol` classes. Method names and arguments match the
  chat functions they stand for today:
  - `ChatData`:
    - notes: `save_note_idempotent`, `update_note_idempotent`, `search_notes`,
      `search_notes_hybrid`
    - memories: `save_memory_idempotent`, `update_memory_idempotent`, `search_memories`,
      `search_memories_hybrid`, `list_memories`, `title_of`, `save_request`
    - tasks: `create_task_idempotent`, `create_task_request`,
      `update_task_deadline_idempotent`, `complete_task_idempotent`, `get_tasks`, `task_title`,
      `open_task_title`
    - turn creates: `run_turn_create`, `turn_seed`
    - web quota: `reserve_web_search`
    - cards: `clear_card_request`, `clear_card_confirm`, `clear_card_append`
    - user: `user_timezone`
    - journal and trackers: today's `journal.*` and `trackers.*` calls; the records plan moves
      these to `RecordsPort`
  - Errors defined in the library: `InvalidInput`, `IdempotencyConflict`, `TURN_KEY_PREFIX`.
    Chat's `db.InvalidInput` subclasses the library's, so `except db.InvalidInput` still works.
- `backend.llm.runner.run_turn_async(message, gemini_client, gemini_aio, model, history,
  user_id, request_id, *, images, control, data: ChatData, checkpointer: BaseCheckpointSaver |
  None, thread_id: str | None)`

- [ ] Write the failing tests:
  - `tests/test_layout.py::test_llm_imports_nothing_from_backend`
  - `backend/llm/test_ports.py::test_chat_data_adapter_implements_every_port_method`
  - `backend/llm/test_ports.py::test_a_turn_runs_on_fake_chat_data` (a fake Gemini saves a
    note into `FakeChatData`; the chat DB is untouched)
- [ ] Run them: FAIL.
- [ ] Move the files, write `ports.py` and `llm_data.py`, and route the calls through `data`.
- [ ] Run the full backend suite, explicitly including `test_turn_logging.py` and
  `test_request_trace.py`, then the frontend tests and the build: PASS.
- [ ] Run `uv run python scripts/evaluate_routing.py run --label llm-library --core --repeats 2`
  and `compare` with the last saved run. The routes must be the same.
- [ ] Commit: `refactor(llm): the agent is a library the chat service runs`.

### Task 3: The auth service, its database and the migration

**Files:**
- Create:
  - `backend/proto/auth.proto`
  - the service: `backend/auth/__init__.py`, `main.py`, `server.py`, `servicer.py`,
    `store.py`, `interceptor.py`
  - `backend/sqlcipher.py`
  - the library: `backend/auth_client/__init__.py`, `client.py`, `interceptor.py`,
    `identity.py`
  - `scripts/migrate_auth.py`
  - tests: `backend/auth/test_store.py`, `test_auth_service.py`; `backend/auth_client/test_interceptor.py`
- Move (`git mv`): the session-related cases of `backend/chat/test_sessions.py` →
  `backend/auth/test_store.py`; `backend/chat/test_interceptor.py` →
  `backend/auth_client/test_interceptor.py`
- Modify: `Makefile` (`proto` builds `auth.proto`; a `make auth` target), `Dockerfile`,
  `compose.yaml` (new `auth` service: no published port, healthcheck), `render.yaml`,
  `deploy/start.sh`

**Interfaces:**
- `backend.sqlcipher.connect(path: str) -> sqlite3.Connection`: today's `get_connection` logic
  (per-process, per-file key derivation). Chat's `db.get_connection` calls it.
- `backend.auth.store`, moved from chat's `db.py` with the same behavior:
  - `create_tables(conn)`
  - `hash_password`, `verify_password`, `register_user`, `authenticate`
  - `create_session(user_id)`, which purges expired sessions only
  - `get_session_user(token) -> int | None` (moves the idle end)
  - `get_session_identity(token) -> tuple[int, str] | None` (checks only)
  - `delete_session`, `get_user_timezone`, `set_user_timezone`
  - `SESSION_TTL_SECONDS`, `SESSION_MAX_LIFETIME_SECONDS`
- `backend.auth.servicer.AuthServicer`, the RPCs in the table above.
  `backend.auth.interceptor.InternalInterceptor` lets `AuthenticateSession` through only with
  `x-internal-token` (`hmac.compare_digest`); `SetUserTimezone` needs a session; the rest are
  public.
- `backend.auth_client`:
  - `AuthClient(target: str, internal_token: str)` with
    `authenticate_session(token) -> tuple[int, str] | None`. It has a 2 s timeout and raises
    `AuthUnavailable` when auth can't be reached.
  - `SessionInterceptor(lookup, public_methods: frozenset[str], on_user=None)`: today's chat
    interceptor behavior, with trace ids, streaming refused and default deny. `AuthUnavailable`
    becomes `UNAVAILABLE`. `on_user(user_id, timezone)` is called after each successful lookup.
  - `identity.current_user_id() -> int` and `current_timezone() -> str`.
- `scripts/migrate_auth.py --chat-db PATH --auth-db PATH`:
  - copies `users` (id, username, password hash, timezone) and live `sessions` into the auth
    DB, keeping ids;
  - then blanks chat's copies: `username = 'user-<id>'`, `password_hash = ''`, and the sessions
    table is emptied;
  - refuses if the auth DB already has users;
  - is safe to run again after a crash mid-way, because it runs in one transaction per
    database, auth first.

- [ ] Write the failing tests:
  - `test_register_login_validate_logout` (real `grpc.aio` server, temp DB)
  - `test_authenticate_session_needs_the_internal_token`
  - `test_authenticate_moves_idle_end_once_a_minute`
  - `test_validate_session_does_not_move_the_idle_end`
  - `test_login_purges_only_sessions`
  - `test_session_interceptor_default_denies_and_refuses_streaming` (fake lookup)
  - `test_session_interceptor_auth_down_is_unavailable`
  - `test_migration_moves_users_and_sessions_and_keeps_chats` (an old-schema chat DB with two
    users, chats and a session: after the migration, login works on auth with the old password
    and chat's foreign keys hold)
  - `test_migration_refuses_a_second_run`
- [ ] Run them: FAIL.
- [ ] Implement the service, the library, the helper and the script. Then run `make proto` and
  `docker compose up --build`: three healthy containers.
- [ ] Run the new tests: PASS. The chat suite is unchanged so far: PASS.
- [ ] Commit: `feat(auth): auth is its own service with its own database`.

### Task 4: Chat and the orchestrator use the auth service

**Files:**
- Create: `backend/chat/local_users.py`
- Modify:
  - `backend/chat/main.py`: chat's interceptor becomes `SessionInterceptor(lookup=
    AuthClient(...).authenticate_session, public_methods=frozenset(), on_user=
    local_users.ensure)`; hourly purge task
  - `backend/chat/db.py`: remove the auth functions and the `sessions` DDL; `users` keeps its
    columns; `_purge_expired` no longer touches sessions; a new `purge_expired()`
  - `backend/chat/chat_service.py`: remove `Register`, `Login`, `Logout`, `ValidateSession`,
    `SetUserTimezone` and `_login`
  - `backend/proto/chat.proto`: delete those RPCs and their messages
  - every `backend.chat.auth_interceptor.current_user_id` import becomes
    `backend.auth_client.identity`
  - the orchestrator: `auth.py` (register, login, logout, `/api/me`, timezone call
    `AuthService`), `grpc_session.py` and `websocket.py` (session checks call `AuthService`),
    `main.py` (an `auth_stub` on a channel to `AUTH_TARGET`)
- Delete: `backend/chat/auth_interceptor.py`
- Test: `tests/orchestrator/test_auth_routes.py`, `backend/chat/test_local_users.py`

**Interfaces:**
- Consumes: Task 3's `AuthClient`, `SessionInterceptor`, `identity`, `auth_pb2` and
  `auth_pb2_grpc`.
- `backend.chat.local_users.ensure(user_id: int, timezone: str) -> None`: inserts the row if
  missing, and updates `timezone` if it changed. One write at most per user per minute, kept in
  an in-process cache.

- [ ] Write the failing tests:
  - `test_login_message_logout_round_trip` (real auth and chat servers, the orchestrator app
    through `httpx.AsyncClient`)
  - `test_socket_frames_do_not_extend_the_session`
  - `test_chat_with_auth_down_is_503_then_recovers`
  - `test_ensure_inserts_a_new_user_and_refreshes_the_timezone`
  - `test_a_new_user_from_auth_can_save_a_note` (the foreign keys hold through `ensure`)
  - `tests/test_layout.py::test_services_import_no_other_service`
- [ ] Run them: FAIL.
- [ ] Switch chat and the orchestrator, and delete the moved code.
- [ ] Run the full backend suite, explicitly including `test_turn_logging.py` and
  `test_request_trace.py`, then the frontend tests and the build: PASS. Run `docker compose up
  --build`, then sign in, chat and sign out in the browser.
- [ ] Commit: `refactor(chat): chat and the web app sign in through the auth service`.

### Task 5: Layout rules and docs

**Files:**
- Modify:
  - `tests/test_layout.py` (the import table above as data, one AST scan)
  - `CLAUDE.md`:
    - Architecture diagram and path table
    - Configuration (the new settings)
    - Invariants: "Services: auth, chat (and records); each owns its own database and no other
      code touches it. Libraries have no process, port or database. `backend/llm` reaches data
      only through `ports.py`. Only `AuthenticateSession` is internal, and it needs
      `x-internal-token`."
    - Session metadata row of the cross-layer table (now auth's settings)
  - `README.md`

- [ ] Write `test_packages_import_only_what_the_table_allows` and run it: PASS. If it fails, fix
  the stray import, not the table.
- [ ] Commit: `docs: three services and the LLM library`.
