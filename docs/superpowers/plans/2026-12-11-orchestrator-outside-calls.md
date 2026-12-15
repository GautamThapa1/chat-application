# Plan 3 of 3: The Orchestrator Is the Only Outside Caller

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the orchestrator the only process that talks to anything outside: Gemini, Tavily,
Web Push and S3. It runs the LLM library for every turn. The chat service keeps only the
conversation, and no service has internet access or outside credentials.

**Architecture (end state of the three plans):**

```text
Browser ──HTTP + /ws──► Orchestrator (FastAPI; the only process with outside keys and internet)
                         ├─ runs each turn with backend/llm (GenerationHub task)
                         ├─ workers: embeddings, reminder pushes, backups
                         └─► Gemini, Tavily, Web Push, S3
                         │ internal network only: x-internal-token + x-user-id
        ┌────────────────┼──────────────────────┐
        ▼                ▼                      ▼
   Auth service     Chat service           Records service
   users,           conversations,         journal, trackers, books;
   sessions         messages, replies,     extraction rules; journal
                    files, cards,          vectors
                    checkpoints; notes,
                    tasks, memories,
                    vectors, job queues
```

- **A message:**
  1. The orchestrator authenticates it (auth).
  2. It reads the turn's context from chat.
  3. It runs the LLM library, which calls Gemini, uses records for data, and uses chat for
     checkpoints and turn keys.
  4. It streams the reply to the browser.
  5. It saves the turn to chat with one atomic `SaveTurn`.
- **Services never call each other.** Only the orchestrator calls them.

**Tech Stack:** Python 3.12, FastAPI, grpc.aio, LangGraph, google-genai, pywebpush, boto3.

**Depends on:** [Plan 1](2026-12-11-auth-service-llm-library.md) and
[Plan 2](2026-12-11-records-service.md).

**Scope change (2026-12-15, option B):** Plan 2 as built moved only journal, trackers and
books into records; notes, tasks, memories, vectors, push subscriptions, reminders and the
embedding queue are still in chat. This plan keeps them there: the job-claim RPCs that Tasks 3
and 4 use are added to **chat**, not records, and the orchestrator's data port for notes, tasks
and memories calls chat. Moving them into records is a later, separate plan ("Plan 2b").

**Spec:** the user's design of 2026-12-11. The orchestrator is the only process that calls
outside APIs; chat handles chatting and replies; records extracts and saves.

---

## Accepted trade-off

The orchestrator faces the internet, and it now also holds the Gemini, Tavily, VAPID and S3
credentials, runs the LLM, and holds `INTERNAL_SERVICE_TOKEN`. A bug in it reaches everything,
which was already largely true, since it fronted every request.

The user chose this on 2026-12-11. These keep it as safe as possible:
- **The services have no outside access.** In compose they sit on an `internal: true` network;
  a test checks that their code imports no outside client.
- **The orchestrator keeps no database.**
- **The model still can't widen its reach.** Tools take the user id from the turn, never from
  model arguments. Deletes are cards over routes the model can't reach. Record saves wait for
  the user's answer.
- **Secrets stay out of logs**, and the never-log-content rule is unchanged.
- **One web process**, as before (the in-memory GenerationHub, locks, rate limits).

## Global Constraints

- **The browser sees no change:** same events, Stop behavior, cards and error messages.
- **The Stop guarantees in `CLAUDE.md` still hold:**
  - a reply is saved only on success, or on Stop with partial text;
  - edit and regenerate replace history only on success;
  - a stopped edit or regeneration becomes a draft;
  - whichever of draft and full reply commits first wins;
  - the final save can't be half-done.
- **Saving a turn is atomic in chat.** `SaveTurn` writes the messages, links the attachments,
  stores the cards and drops the replaced turns in one transaction, keyed by `request_id`.
- **Settings move.** `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`,
  `GEMINI_MAX_INPUT_TOKENS`, `TAVILY_API_KEY`, `WEB_SEARCH_*`, `VAPID_*`, `BACKUP_S3_*` and
  `AGENT_CHECKPOINTS` are read by the orchestrator only. The services stop reading them, and
  compose, Render, README and `CLAUDE.md` are updated to match.
- **The 8 MiB gRPC cap.** Attachment bytes for Gemini are fetched one file per
  `GetAttachment` call (4 MB maximum each).

## Review Focus

1. **Stop at every moment of a turn** (before text, mid-stream, during a tool, during the final
   save) gives the same results as today's Stop tests. Task 2: the ported
   `tests/orchestrator/test_websocket.py` Stop cases, run against real chat and records servers.
2. **The web app restarts mid-turn.** Nothing half-saved: either `SaveTurn` committed or nothing
   did, and tool writes in records stay, as today. Task 2:
   `test_restart_mid_turn_leaves_no_half_saved_turn`.
3. **A service process trying to reach the internet** fails in compose. Task 5:
   `test_services_import_no_outside_client`, plus the compose network check.
4. **A reminder due while the orchestrator is down** is sent once after it comes back. Task 4:
   `test_reminder_due_during_downtime_is_sent_once`.
5. **The backup of all three databases** restores to working services. Task 4:
   `test_snapshots_of_three_services_restore`.

---

### Task 1: Chat offers what a turn needs

**Files:**
- Modify: `backend/proto/chat.proto`, `backend/chat/chat_service.py`, `backend/chat/db.py`
- Test: `backend/chat/test_turn_rpcs.py`

**Interfaces (new chat RPCs, all internal):**
- `GetTurnContext(conversation_id, mode, message_id, assistant_message_id, message,
  attachment_ids) → revision, history, attachment_ids, replace_assistant_id, anchor,
  create_anchor, seed`: today's `_prepare_turn` without loading bytes. It returns the whole
  history. Trimming it to `GEMINI_MAX_INPUT_TOKENS` needs `count_tokens`, a Gemini call, so the
  orchestrator does it with the library's `bounded_contents_async`, as the turn does today.
- `SaveTurn(conversation_id, mode, request_id, message, reply, attachment_ids,
  replace_assistant_id, change_cards_json, keep_clear_cards, stop_save, require_claim) → outcome`:
  today's `_save_turn` and the stop saves in one place, with the same outcomes (`saved`,
  `already_completed`, `not_claimed`, `ReplyStopped` as `ABORTED`).
- `ClaimStop` and `SaveStoppedDraft`: unchanged.
- Checkpoints for an RPC-backed LangGraph saver: `GetCheckpoint(thread_id)`,
  `PutCheckpoint(thread_id, checkpoint, metadata, writes)`, `KeepLatest(thread_id)` and
  `ForgetThreads(user_id)`.
- Also: `ReserveWebSearch(user_id)` → allowed or refused, and `JournalQuestionState` get and put.

- [ ] Write the failing tests:
  - `test_get_turn_context_matches_prepare_turn` (each mode)
  - `test_save_turn_is_atomic_and_idempotent`
  - `test_save_turn_respects_a_stop_claim`
  - `test_checkpoint_rpcs_round_trip_and_keep_latest`
- [ ] Run: FAIL. Implement by moving today's code behind the RPCs. Run: PASS.
- [ ] Commit: `feat(chat): the RPCs a turn needs`.

### Task 2: The orchestrator runs every turn

**Files:**
- Create:
  - `backend/orchestrator/turns.py` (runs a turn: context, LLM, streaming, `SaveTurn`)
  - `backend/orchestrator/llm_ports.py` (`ChatPort` over chat RPCs and `RecordsPort` over
    records RPCs)
  - `backend/orchestrator/checkpoints.py` (`RpcCheckpointSaver`)
- Modify:
  - `backend/orchestrator/websocket.py`: GenerationHub runs `turns.run`; Stop now cancels the
    local task directly; the claim and save order is unchanged
  - `backend/chat/chat_service.py` and `chat.proto`: `StreamMessage` is deleted
  - the proposal routes resume the graph in the orchestrator; `ResolveRecordProposal` moves
    there
  - `tests/test_layout.py`: the orchestrator may import `backend.llm`
- Test: `tests/orchestrator/test_turns.py`, the ported Stop and stream tests

**Interfaces:**
- `turns.run(identity, frame, emit) -> None`, which emits today's events (`start`, `chunk`,
  `tool_result`, `complete`, `cancelled`, `error`).
- `RpcCheckpointSaver(chat_stub, identity)`: a `BaseCheckpointSaver` calling Task 1's RPCs.
- The ports raise the library's `InvalidInput` for `INVALID_ARGUMENT`, so the model still sees
  argument errors.

- [ ] Write the failing tests:
  - `test_a_turn_runs_in_the_orchestrator_and_saves_through_chat`
  - `test_restart_mid_turn_leaves_no_half_saved_turn`
  - the ported Stop, regenerate, edit, attachment and failure-record tests
  - `test_turn_logging` with the marker string, now against the orchestrator's logs
- [ ] Run: FAIL. Move the turn and delete `StreamMessage`. Run the full suites and the build:
  PASS. Then check in the browser: a message, Stop, edit, regenerate, an image, and a journal
  Save.
- [ ] Commit: `refactor: the orchestrator runs every turn`.

### Task 3: Embeddings for search are made by the orchestrator

**Files:**
- Create: `backend/orchestrator/embeddings_worker.py`
- Modify: the `search_*` ports embed the query in the orchestrator and pass `query_vector` to
  records; delete `backend/chat/embedding_worker.py`

**Interfaces:**
- The worker loops `chat.ClaimEmbeddingJobs` → `backend.llm.embeddings` →
  `chat.StoreVectors` (notes and memories), with today's retry and lease behavior. Journal
  vectors keep going to `records.UpsertJournalVector`.
- Search RPCs on chat take a `query_vector` from the orchestrator.

- [ ] Write the failing tests:
  - `test_saved_note_gets_a_vector_from_the_orchestrator_worker`
  - `test_search_passes_the_query_vector`
- [ ] Run: FAIL. Implement. Run: PASS.
- [ ] Commit: `refactor: embeddings are made by the orchestrator`.

### Task 4: Reminders, web search and backups from the orchestrator

**Files:**
- Create: `backend/orchestrator/reminders_worker.py`, `backend/orchestrator/backups.py`
- Modify: delete chat's `task_reminder_worker.py` and `db_backup.py` (Tavily already runs in
  the library inside the orchestrator since Task 2)

**Interfaces:**
- **Reminders:** loop `chat.ClaimDueReminders` → Web Push → `chat.AckReminder(sent|gone|retry)`;
  `gone` deletes that subscription.
- **Backups:** every `BACKUP_INTERVAL_SECONDS`, stream `Snapshot` from auth, chat and records,
  and upload each to `BACKUP_S3_PREFIX/<service>/`. Chat and auth gain `Snapshot` like records.

- [ ] Write the failing tests:
  - `test_reminder_due_during_downtime_is_sent_once`
  - `test_gone_subscription_is_removed`
  - `test_snapshots_of_three_services_restore`
- [ ] Run: FAIL. Implement. Run: PASS.
- [ ] Commit: `refactor: reminders and backups go out through the orchestrator`.

### Task 5: Lock the services down, and document it

**Files:**
- Modify: `compose.yaml` (`internal: true` network for auth, chat and records; only `app` on
  the outside network), `render.yaml` and README (one container can't isolate the network, so
  the code rule and the test carry it), `CLAUDE.md` (Architecture, Chat pipeline, Agent paths,
  Invariants, Configuration, Known defects), `tests/test_layout.py`

- [ ] Write `test_services_import_no_outside_client` (no `google.genai`, `tavily`, `httpx`
  outbound clients, `pywebpush` or `boto3` under `backend/auth`, `backend/chat` or
  `backend/records`), and check in compose that a service can't resolve `generativelanguage.googleapis.com`.
- [ ] Run the full suites and the build: PASS.
- [ ] Commit: `docs: the orchestrator is the only outside caller`.
