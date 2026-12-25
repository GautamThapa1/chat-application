# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Luma is a multi-user AI chat app with saved conversations, notes, long-term memory, tasks
with Web Push reminders, a journal, number trackers, books read (behind a switch), and
PNG/JPEG/PDF attachments, and questions about uploaded documents (behind a switch). A React/Vite
frontend talks to a FastAPI web app, which calls four gRPC services: auth (users and sessions), chat (conversations, attachments and the agent's
saved state), records (notes, memories, tasks, journal entries, tracker records and books,
with the rules for extracting them) and rag (uploaded documents). Each owns its own SQLCipher file. The web app runs
the LangGraph agent on Gemini and calls the outside APIs (Gemini, Tavily, Open-Meteo, Web Push). The services
call only their own S3 backup, except rag, which also calls Gemini (embeddings only) and Qdrant.

[README.md](README.md) covers features and deployment but is stale in places. When this file
and the source disagree, trust the source and fix this file.

**Never read, print, or commit `.env` or `*.pem` files.** Refer to settings by name only.

## Commands

Requires Python 3.12, `uv`, and Node 22. Run from the repo root unless the command starts with `cd`.

| Task | Command |
|---|---|
| Install | `uv sync` and `cd frontend && npm ci` |
| Full stack on :8000 | `docker compose up --build` |
| Local backend | `make service`, `make auth`, `make records` and `make back` in separate terminals, plus `make rag` and a Qdrant server for documents (`.env` needs `INTERNAL_SERVICE_TOKEN`) |
| Frontend dev server on :5173 | `cd frontend && npm run dev` (proxies to `BACKEND_URL`, default :8000) |
| Backend tests | `DATABASE_KEY=test-key make test` (runs in parallel with pytest-xdist, `-n auto`: about 40 s instead of 13 min; add `-n 0` to run serially if a failure looks like two tests sharing state) |
| One backend test | `DATABASE_KEY=test-key uv run pytest tests/orchestrator/test_websocket.py -k cancel` |
| Frontend tests | `cd frontend && npm test` |
| One frontend test | `cd frontend && npx vitest run -t "memory card"` |
| Frontend build | `cd frontend && npm run build` |
| Regenerate gRPC code | `make proto` |
| Evaluate web search (live APIs) | `uv run python scripts/evaluate_web_search.py run --label <change>` (`--core`: 12 questions, `--max-calls`); grade `grading.csv`, then `report <run>`; `history` compares runs (saved in git-ignored `eval_results/`) |
| Evaluate routing (live Gemini, router only) | `uv run python scripts/evaluate_routing.py run --label <change>` (cases in `scripts/routing_cases.json`, 3 runs each); `report <run>`, `history`, `compare <before> <after>`. Run before and after changing `router.txt`, `TRANSFERS` or the code checks; on the free tier use `--core --repeats 2` (about 40 calls) |
| Evaluate whole agent turns (live Gemini) | `uv run python scripts/evaluate_agents.py run --label <change>` (cases in `scripts/agent_cases.json`: tools called, data after the turn, cards, reply words; 2 runs each, a fresh user per run); `report <run>`, `history`, `compare <before> <after>`. Run before and after changing any prompt; on the free tier use `--core --repeats 1` (about 30 calls) |
| Evaluate document search (live embeddings, about 215; `--reuse <run>` keeps saved question scores, about 175) | `uv run python scripts/evaluate_documents.py run --label <change>`; `report <run>` tries other cut-offs with no call. Run after changing the embedding model, `backend/rag/search.py` or `CHUNK_CHARS`; it set `DOCUMENT_MIN_SCORE` and `DOCUMENT_MIN_KEYWORD` |
| Measure memory in 512 MB, as on Render (no key or quota; about 40 s) | `docker build -t luma-memtest:local .`, then `uv run python scripts/measure_memory.py` with and without `--tracing`, one at a time |
| Offline evals (no API call; CI runs them) | `make evals`; record with `uv run python scripts/offline_evals.py record --suite routing\|agents\|documents` (live Gemini; `--core`, `--stale`, `--only`, `--max-calls`) |
| Logs | `docker compose logs -f app service`; set `LOG_LEVEL` and `LOG_FORMAT` (`text` or `json`) |

- No linter or formatter is configured.
- Live evaluations share the Gemini free-tier daily quota with the app: 500 requests per day per
  **project** and model (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, seen 2026-12-08),
  reset at midnight Pacific. Keys in the same project share it, so give evals a key from another
  project. Both scripts take `--core` (cases marked `"core": true`) and `--max-calls`, and stop
  at the first 429 without scoring that case (`scripts/eval_budget.py`).
- **Offline evals** (`scripts/offline_evals.py`, recordings in `scripts/recordings/`) replay recorded
  Gemini answers to the real code and fail CI when a case that passed when recorded fails now. They
  cannot judge a new prompt or model: a case shows as stale, and is not held against the build, when
  its text, the model, or the shipped prompt or tools of an agent it used changed (`shipped_prompts`).
  Recorded so far: the core routing cases, seven documents ones and ten agent cases; the rest show as not recorded. After changing a prompt, a tool declaration or the model, run the
  live evaluation, then `record --stale`. Never record again only to make a failing case pass.
  Recordings are public: only made-up cases (web search is left out, it would hold page text).
- `evaluate_agents.py` makes its own throwaway databases, records included (no service to start). Its runs from
  `d1b7561` (2026-12-23) to 2026-12-24 seeded another database than the turns read, so cases with `setup`
  ran on an empty account: do not trust `task-rename` 0/4 or the first `rename-` run.
- Local runs need `DATABASE_KEY` and `GEMINI_API_KEY` in `.env`. There is no `.env.example`.
- The Docker stack and `make back` both use port 8000, so run one at a time.
- Backend tests live in **both** `tests/` and `backend/chat/test_*.py`. They use fake Gemini
  clients (`backend/llm/fake_async.py`, `backend/chat/grpc_test_support.py` for
  gRPC) and temporary databases, so no real secrets are needed.
- CI ([ci.yml](.github/workflows/ci.yml)) runs backend tests and the offline evals, fails if `make proto` changes
  `backend/generated/`, then runs frontend tests and the build. Before finishing a change, run
  backend tests, frontend tests and the build.

### Smoke check in a browser

Unit tests use fake Gemini clients and a simulated DOM, so they pass while the real app can still
misbehave. No automated browser test exists yet. Until one does, after a change that a user can
see, or that touches sign-in, the chat pipeline, cards or a sidebar list:

1. Rebuild (`docker compose up --build -d`) and open `http://localhost:8000`.
2. Check the changed screen, then these: sign in and out; send a message and get a reply; reload
   and see it saved; add a task and tick it; save a journal card; open each sidebar tab.
3. Screenshot every screen you changed, narrow and wide, and look at it. An action needs visible
   feedback while it runs and when it ends.
4. Say in the final report what was checked and what was not (signed-in screens need a test
   account; live replies use Gemini quota). Never report an unchecked screen as working.

A bug found by hand gets a failing test before its fix.

## Architecture

```text
React/Vite ──HTTP /api/* + one WebSocket /ws──► FastAPI "orchestrator" (backend/orchestrator/)
                         │  runs every turn with backend/llm (TurnRunner) ─► Gemini, Tavily
                         │  workers: embeddings ─► Gemini; task reminders ─► Web Push
                         │ auth.proto :50053     │ chat.proto :50051      │ records.proto :50052
                         │ sign-in;              │ x-internal-token,      │ (internal token + user)
                         │ AuthenticateSession   │ x-user-id, x-user-tz   │
                         ▼                       ▼                        ▼
        gRPC auth service          gRPC chat service (backend/chat/,  gRPC records service
        (backend/auth/): users,    grpc.aio; DB work in a 64-thread   (backend/records/): notes,
        passwords, sessions,       pool): conversations, drafts,      memories, tasks, reminders,
        timezones; own file        attachments, checkpoints, turn     push subscriptions, vectors,
        (AUTH_DB_PATH)             markers, delete cards; serves the  Undo cards, journal, tracker
                                   turn (GetTurnContext, CallData,    records, books; Normalize;
                                   SaveTurn); own file (DB_PATH)      own file (RECORDS_DB_PATH)
```

The **rag** service (:50054, `backend/rag/`, `rag.proto`, `RAG_DB_PATH`) is left out of the drawing: the web
app calls it like the others, and it calls Gemini (embeddings) and Qdrant.

No service calls another (plan 2b, `docs/superpowers/plans/2026-12-15-plan-2b-items-to-records.md`):
the web app calls each. Each service backs up its own file to S3.

Two kinds of package. **Services** have a process, a port, a contract and a database: auth,
chat (deployed as `service`), records and rag. **Libraries** have none of those and are imported: `backend/llm`
(the agent; data only through `backend/llm/ports.py`: `ports.ChatData` is the web app's
`RemoteData`, notes, memories and tasks in records and the rest (turn seed, web-search quota,
delete cards, timezone, journal-question state; `backend/chat/llm_data.py`) over chat's
`CallData`; `ports.RecordsPort` is `RecordsAdapter`, straight to records through
`backend/orchestrator/records_client.py`; both in `backend/orchestrator/llm_ports.py`), `backend/internal_auth.py`, `backend/sqlcipher.py`,
`backend/text_match.py` (keyword scoring, for records and rag), `backend/db_backup.py` and `backend/s3_store.py`. `tests/test_layout.py` enforces who may import whom.

The orchestrator runs the agent (plan 3, `docs/superpowers/plans/2026-12-11-orchestrator-outside-calls.md`):
`turns.TurnRunner` reads a turn's context from chat (`GetTurnContext`, then each file with
`GetAttachment`), runs `backend/llm` with the web app's Gemini clients, its ports
(`RemoteData`, `RecordsAdapter`, which take the user from the turn's identity, `turn_identity`,
and refuse any other) and checkpoints over chat's checkpoint RPCs (`RpcCheckpointSaver`), and saves with
`SaveTurn` (one transaction). `SessionStub.StreamMessage` routes to it, so `websocket.py` reads
the same `ChatEvent`s chat's old stream sent. The orchestrator keeps no database: all data
access lives in the services. Card answers (list, Save/Dismiss, typed yes/no) run in the web
app too (`backend/orchestrator/proposals.py`, saves in `record_logic.py`): they resume the graph
over the checkpoint RPCs, with no model call, under a per-thread lock (one web app process), and
read the turn marker with chat's `GetTurnMarker`.

| Path | Contents |
|---|---|
| [backend/orchestrator/](backend/orchestrator/) | Entry [main.py](backend/orchestrator/main.py), HTTP routers (sidebar lists: `notes.py`, `tasks.py`, `journal.py`, `trackers.py`, `books.py`, `memories.py`; journal, trackers and books call records through `records.py`), [websocket.py](backend/orchestrator/websocket.py) |
| [backend/auth/](backend/auth/) | Auth service: [main.py](backend/auth/main.py), [servicer.py](backend/auth/servicer.py) (AuthService), [store.py](backend/auth/store.py) (users, sessions), [legacy_import.py](backend/auth/legacy_import.py) (first-start copy of chat's old users) |
| [backend/chat/](backend/chat/) | Chat service: entry [main.py](backend/chat/main.py), [chat_service.py](backend/chat/chat_service.py) (servicer), [db.py](backend/chat/db.py) (conversations, drafts, turn seeds and markers, delete cards, web-search quota), [local_users.py](backend/chat/local_users.py), [llm_data.py](backend/chat/llm_data.py) (what `CallData` serves), [checkpoint_store.py](backend/chat/checkpoint_store.py), [clear_cards.py](backend/chat/clear_cards.py) (card storage) |
| [backend/records/](backend/records/) | Records service: [main.py](backend/records/main.py), [server.py](backend/records/server.py), [store.py](backend/records/store.py) (idempotent writes), `items.py` (notes and memories, their vectors and embedding jobs, retry rows), `news.py` (shared news articles, their vectors and the once-a-day claim), `tasks.py` (tasks, reminders, push subscriptions), `turn_creates.py` (creates keyed on the turn, lasting Undo cards), `search.py` (keyword and vector search), `journal.py`, `trackers.py`, `books.py`, [types.py](backend/records/types.py) (each type's tool schema and prompt section, `ListRecordTypes`), [normalize.py](backend/records/normalize.py) with `dates.py` and `units.py` (extraction rules), [legacy_import.py](backend/records/legacy_import.py) (one-time copy from chat) |
| [backend/orchestrator/news_worker.py](backend/orchestrator/news_worker.py), [news_fetcher.py](backend/orchestrator/news_fetcher.py), [news.py](backend/orchestrator/news.py) (the sidebar's `GET /api/news`), [backend/llm/news_tools.py](backend/llm/news_tools.py), [citations.py](backend/llm/citations.py), [chunking.py](backend/llm/chunking.py) | News: the daily worker (fetch, store, embed), the safe feed parser, the `search_news` tool, `[n]` to link rewriting, text splitting |
| [backend/rag/](backend/rag/) | RAG service: [main.py](backend/rag/main.py), [server.py](backend/rag/server.py), [documents.py](backend/rag/documents.py) (documents, passages, a copy of each vector, the day's embedding counts), `document_text.py` (starts the PDF reader, checks its answer; txt and md), `read_pdf.py` (the reader process: pypdfium2, pypdf as fallback), `layout.py` (tables and page columns out of words and lines; pure), `passages.py` (blocks to passages, Markdown tables), [worker.py](backend/rag/worker.py) (embeds and fills Qdrant), [files.py](backend/rag/files.py) (the kept PDFs), [vector_index.py](backend/rag/vector_index.py) (Qdrant), [search.py](backend/rag/search.py), `limits.py` |
| [backend/llm/document_tools.py](backend/llm/document_tools.py), [backend/orchestrator/documents.py](backend/orchestrator/documents.py), [rag_client.py](backend/orchestrator/rag_client.py) | The documents specialist's tools, the Documents screen's routes, the library's documents port |
| [backend/internal_auth.py](backend/internal_auth.py), [backend/sqlcipher.py](backend/sqlcipher.py), [backend/db_backup.py](backend/db_backup.py) | Shared by the services: the internal-identity interceptor, SQLCipher connections, S3 backups |
| [backend/chat/attachments.py](backend/chat/attachments.py), [backend/orchestrator/attachments.py](backend/orchestrator/attachments.py) | Attachment storage (images and PDFs), quotas and purge (service); upload, download and delete routes (orchestrator) |
| [backend/llm/](backend/llm/) | Agent graph, Gemini adapter, tool wrappers |
| [backend/proto/chat.proto](backend/proto/chat.proto), [auth.proto](backend/proto/auth.proto), [records.proto](backend/proto/records.proto) | gRPC contracts. `backend/generated/` is generated: never hand-edit it |
| [backend/llm/embeddings.py](backend/llm/embeddings.py), [search.py](backend/records/search.py) | Embedding helpers and vector comparison |
| [backend/orchestrator/proposals.py](backend/orchestrator/proposals.py), [record_logic.py](backend/orchestrator/record_logic.py), [llm_ports.py](backend/orchestrator/llm_ports.py), [records_client.py](backend/orchestrator/records_client.py) | Card answers, record saves, the library's ports, the sync records client (web app) |
| [shared_common/common/log.py](shared_common/common/log.py) | Logging and trace IDs |
| [frontend/src/](frontend/src/) | [chatStore.js](frontend/src/chatStore.js) holds the app logic (the Documents screen's is in [documentsStore.js](frontend/src/documentsStore.js), wired in by it); `components/` only render it (`components/library/` is the sidebar library) |
| [deploy/start.sh](deploy/start.sh), [Dockerfile](Dockerfile), [compose.yaml](compose.yaml), [render.yaml](render.yaml) | Deployment |

### Chat pipeline

1. **Socket auth:** a session cookie, or a 30 s single-use ticket from `POST /api/ws-ticket`.
   The Origin header is checked ([auth.py](backend/orchestrator/auth.py)); the session is checked
   with auth's `ValidateSession`.
2. **Frames:** [websocket.py](backend/orchestrator/websocket.py) revalidates the session on every
   frame and handles `ping`, `sync`, `seen_failure`, `cancel` and `message`. Limits: one reply per
   conversation, 10 messages per minute per user.
3. **Generation:** `GenerationHub` runs each reply as an asyncio task that survives socket
   disconnects. `sync` returns `active`: `generations` (running replies) and
   `failed` (kept error records); `ping` returns `pong`. The hub keeps one error terminal per user and conversation for 900 s
   (`_FAILURE_TTL_SECONDS`), so a page that missed it still shows it. The frame `seen_failure`
   drops it (handled before the rate limit) and a new generation drops it. The browser
   (`showMissedFailures`) shows it through `failGeneration`, dedupes by request id and acks.
4. **Turn:** `TurnRunner.stream` (orchestrator) gets the turn's context from chat's
   `GetTurnContext` for mode `message`, `edit` or `regenerate` and runs the agent (at most 40 turns
   at once, `MAX_CONCURRENT_TURNS`). Text is optional when files are attached (`attachment_ids`, at most 3, new
   messages only). The files (images or PDFs) are loaded and validated at the start of the turn and
   sent to Gemini only on that turn. Edit and regenerate re-send the target message's files.
   History replays a blank user message as `[File attached]` (`ATTACHMENT_PLACEHOLDER`).
5. **Events:** `start`, `status` (what the turn is doing until its text arrives: a specialist's
   name when it is chosen, a tool's name just before it runs, `reading_entries` and `reading` with a
   count, `checking_memories`, and the web answer's `searching`, `writing`, `checking`; names and
   counts only, never saved; the words are in [waitingText.js](frontend/src/waitingText.js)), `chunk` (with an offset), `tool_result`, then exactly one of `complete`,
   `cancelled` or `error`.
6. **Saving:** the service writes to the database after generation and *before* sending
   `completed`, so `complete` means the reply is saved. Attachments are linked to the user message
   (`link_to_message`) in the same transaction as the saved reply, so only a saved reply keeps them.
   - A normal message and its reply are saved only on success, or on Stop with partial text.
   - A failed generation saves neither.
   - Edit and regenerate replace history only on success. Stopped ones are kept as drafts
     (`stopped_drafts`, `SaveStoppedDraft`) that never enter history, search, indexing or model
     context. A draft is refused if the history changed since the reply started (`Started.revision`).
     Whichever of draft and full reply commits first claims the `request_id` (`kind`) and wins.
   - On Stop the orchestrator first calls the unary RPC `ClaimStop`, which records kind `stopping`
     in `conversation_response_requests`; then it cancels through the guarded `_cancel_task` (never
     while a stopped reply is being saved: `Generation.saving_stopped`). The service's final save
     raises `ReplyStopped` on `stopping` and ends the stream with no terminal event, which the
     orchestrator treats as stopped. If the claim answers `already_completed`, the reply finishes
     normally; if the claim RPC fails, it cancels anyway. Both sides then save the stopped text
     (`stop_save=True` sets kind `stopped` and `user_message_id`; a draft sets kind `draft`): the
     service itself, on every stop path (cancel, `GeneratorExit` at a yield, `TurnStopped`, and
     `ReplyStopped`, which keeps the whole reply), through `_save_claimed_stop` with
     `require_claim=True`, which writes nothing without a `stopping` claim (a plain disconnect saves
     nothing); and the orchestrator as a backup, `SaveConversation` or `SaveStoppedDraft`, 2
     attempts. The first to commit wins; the other gets `saved`. Since turns run in the
     orchestrator, its save of the shown text runs right after a successful claim and before the
     cancel (`Generation.early_save`; the stop path reuses its result), and chunks that arrive
     after Stop are not shown, so the saved text is what the browser showed. A crash between the
     claim and that save (one RPC) still loses the text. A failed backup on a new message is reported (`draft:
     "failed"`); the browser adds that to the stop notice. The prompt is saved as sent, not
     stripped: the browser compares it. The auth interceptor closes the handler with its stream
     (`aclosing`), so a close at a yield runs the save in the request's own context.
     Stop cancels the handler (grpc.aio) and abandons the in-flight Gemini request. A tool already
     running in its thread finishes and its write stays; `TurnControl` starts no new model or tool
     call. The final save is shielded, so a cancel landing mid-save still commits. A client cancel
     re-raises `CancelledError`, saving only a claimed Stop's text. At most 40 streams run at once.
   - Tool writes (notes, tasks, memories) happen during the turn and stay even if the reply fails.
7. **Browser:** routes events by conversation and request ID, then reloads the saved messages.
   The address names the open chat (`?chat=<id>`, `syncAddress` in `chatStore.js`): choosing a
   chat or New chat adds a history entry, so Back and Forward move between chats; a reload or
   sign-in opens the chat it names, and a missing one (404) falls back like a deleted chat.

### Agent

Flow: [runner.py](backend/llm/runner.py) → [graph.py](backend/llm/graph/graph.py)
→ [supervisor.py](backend/llm/graph/supervisor.py) → [nodes.py](backend/llm/graph/nodes.py).
There is one graph shape. A **router** makes one streamed call and either answers directly or calls
`transfer_to_notes` / `_tasks` / `_search` / `_journal` / `_trackers` / `_web` / `_task_list` (and `_news` while `NEWS_FEEDS` is set, `_weather` while `WEATHER_ENABLED` is on, `_documents` for a user who has some) (at most 3, run in order; it never gets control back).
Each specialist runs a Gemini → tools loop with only its tools (`AGENTS` map), starting from the
conversation, never another agent's tool calls; the router's instruction is added to its prompt.
Replies are joined with a blank line. Each turn logs its route (`log_route`: agent names, skipped
parts, code reroutes, unknown transfers, paging; never instructions or message text). A transfer
name with extra words (`transfer_to_tasks_specialist`, seen live) goes to the longest agent name it
starts with (`known_agent`) and is logged as a reroute. Agent prompts are sections of `system_prompt.txt` plus
`prompts/agents/<name>.txt`, so shared rules live once. Agent files follow one layout: Role,
Scope, Rules, Reply, Examples (calls written as text only to describe them; the
examples avoid the evaluation cases' messages so the scores stay honest). Every tool must belong to exactly one
specialist (tested). Fake Gemini clients in older tests answer the router with `router_handoff`
(`fake_async.py`).

- **Attached files:** a question about a file sent with the message (or a file with no words) is the router's
  to answer. Seen live: "what is the picture about?" saved a note and gave no answer, so besides the prompts
  code drops a notes or tasks hand-off then (`_only_asks_about_a_file`, logged as `notes->dropped`), unless the
  message has a word about saving, notes or tasks; with nothing left the router is asked once more with no transfers.
- **Record proposals** (journal and tracker saves wait for the user;
  [confirm.py](backend/llm/graph/confirm.py), [proposals.py](backend/orchestrator/proposals.py), [record_logic.py](backend/orchestrator/record_logic.py)):
  the journal and trackers tools never write. They add a proposal (`llm/proposals.py`:
  `{proposal_id, type, action, record_id, base_version, fields, summary, created_at}`) to
  `TurnControl.proposals`; after the last specialist `park_records` keeps the ones this turn
  made or corrected (`touched`) in the graph state, clears the conversation from it, and
  `confirm_records` stops at an `interrupt()`. A card's Save or Dismiss
  (`/api/conversations/{id}/record-proposals`, answered in the web app by `proposals.resolve`)
  resumes the thread under a per-thread lock with `{proposal_id, decision, edits}`; the node
  applies that one proposal (`record_logic.apply` in records, idempotency key `proposal:<id>`), sets
  `last_outcome` (`saved`, `dismissed` or `refused` with a message: "This draft is no longer
  pending.", "This draft expired." after 24 h, "Could not save right now. Try again." when the
  store is down, or a validation message; refused ones stay pending) and waits again while others
  remain. Any new run on the chat starts the graph afresh, which ends the pending cards; a new
  message's run first carries them into `TurnControl.proposals` (`runner._carry_proposals`), so it
  can correct or repeat one, and only those it touches stay. A failed or stopped turn drops the
  thread (`proposals.end_turn`: `forget_thread` and chat's `EndTurn`), so it leaves no cards. Because the
  web app may die mid-turn, `GetTurnContext` writes a turn marker (`turn_markers`,
  chat's `record_proposals.begin_turn`): parked cards stay hidden from listing, typed answers and
  Save/Dismiss while an unsaved turn other than the asker's own is running; a marker whose request
  saved a reply is cleared; one older than `TURN_MARKER_STALE_SECONDS` (240), or replaced by the
  next turn, is a turn that died, and its thread is dropped. Dismissed journal events are
  kept as hashes (`dismissed`, `proposals.event_key`) so they are not offered again.
- **Journal** (English only): `transfer_to_journal` is a tool specialist that only reads or
  proposes; entries change only through a saved proposal (card, or a typed `yes`/`no` right
  after a reply ending with the offer line, `proposals.typed_answer` in the web app).
  The user may also edit or delete one from the sidebar (see Sidebar library), or delete the whole
  journal with a delete-all card (`clear_journal`, which also drops `journal_questions`; a
  pending edit or delete card is then refused as changed).
  `transfer_to_journal_question` ([journal_question.py](backend/llm/graph/journal_question.py))
  is not a tool loop: code selects entries (`journal.matching_ids`, periods in `journal_dates.py`),
  one reading call with no tools, history or memories answers in JSON (a topic search keeps
  entries it cannot compare by meaning, after the ranked ones), and code keeps only given
  IDs and adds sources, 50-entry pages and fixed replies. `more` / `next page` skips the router, only right after a reply offering it.
  `journal_questions` holds IDs and the user's questions per chat for pages and follow-ups.
  A journal question whose message has no word about the user or journal (`about_the_user`) is
  sent to web search instead, unless it follows an earlier journal question. A follow-up reads
  no cited entry outside its new selection. Proposing the same title and date updates the
  pending proposal. The browser hides the cards on send and reloads what the server kept when
  the reply ends: `GET /api/conversations/{id}` carries the waiting cards (`record_proposals`,
  `clear_cards`), so they show together with the saved reply. Each is `null` if its read failed or took
  over 2 s (`_CARDS_TIMEOUT_SECONDS`), and the browser then asks that card route on its own, as it does
  when a card was answered during the load (`journalSeq`, `clearSeq`).
  `update_journal_entry` with only an `entry_id` ("I'll edit it myself") opens the entry on a card
  that starts in its editor (`unchanged`, no "reply yes" line); saving it unedited is refused.
  Asked to edit or delete without naming an entry, the agent writes the entries as a numbered list
  in its reply (tool results are never shown) and asks which one.
  Hand-offs past 3 are named in a fixed closing line.
  A regenerated reply may re-offer a draft (even a dismissed one), never edit or delete, and
  never one its message already saved, however it is worded now: a saved journal entry or book
  keeps a hash of the message it came from (`source_hash`, `proposals.message_source`: the
  chat, the turn's anchor and seed, and the message's words, so an edit of the message is a new
  source), and Regenerate asks records (`SavedFromMessage`); a deleted entry may be offered
  again. Entries saved before the column existed fall back to the old check (same title, same
  day).
  In a journal turn `save_memory` is refused unless the message says "remember" or "memory".
  The journal specialist's text is held like trackers' and books' (`HELD_AGENTS`): a refused draft
  call (an edit the entry already matches, already saved, dismissed, the draft cap, an entry
  that is gone) keeps its reason on the turn (`TurnControl.journal_errors`), and if the held text
  still claims a card ("ready to confirm", "on the card") code shows "Nothing was changed.
  <reason>" instead (`nodes._release_card_text`). A Stop during that call saves no partial text.
- **Trackers** (records with numbers): `transfer_to_trackers` is a tool specialist that only
  proposes. `propose_tracker_record` (one per record; "5 km in 28 min" is one record with two
  amounts) and `correct_tracker_record` (changes what was logged last in the chat: the pending
  proposals of the newest message that made one, or a record saved after them as an edit
  proposal; several matches go back to the model to ask; `match`, a word of a record's note, names one of the records the newest message made, and `all_from_message` changes all of them, never with amounts)
  ([tracker_tools.py](backend/llm/tracker_tools.py)). Every amount must be a number written
  in the user's message (`numbers_in`), so values are never filled in. A record's day comes from the user's words in code (`dates.in_message`: today, yesterday,
  a weekday, `last <weekday>`, YYYY-MM-DD; one day named wins over the model's `date`, also in a
  correction); a message with a stretch of time ("this week") and no day is refused with "Which
  day was it?". An answer to one of the trackers' questions ("Which day was it?", "What was the N
  for?", "How much was it?") joins the user messages that led to it (up to four, stopping at any
  other reply; one with an amount of its own stands alone), so a record can be built from
  several short answers (`_with_earlier_answers`).
  The trackers specialist's text is held, and if it claims a card after every call was refused
  it is replaced by "Nothing was changed." and the refusal. Money is two units, `npr`
  (`rs`, `rupee(s)`, `npr`; shown "Rs 1,250") and `usd` (`$`, `dollar(s)`, `usd`; shown "$5"),
  never added together; any other currency word (`inr`, `eur`, `money`, ...) is refused with
  `CURRENCIES_ONLY`, and the prompt uses npr when none is named. A totals question may say unit
  `money` for both. Units and categories are
  fixed ([tracker_units.py](backend/llm/tracker_units.py): npr, usd, km, min, pages, count; hours
  become minutes and metres km). The same message in the same chat returns its still-pending proposal
  (any age) or a record saved from it within 10 minutes; within one reply, identical records are
  kept apart only as often as the message writes the amount (a split hand-off may draft twice).
  Unknown categories or units in a totals question get a fixed reply listing the valid ones. Records change only when a card is saved (`record_logic.apply`) or the user edits or
  deletes one from the sidebar (see Sidebar library).
  To delete one, the agent lists records (`list_tracker_records`: ids, newest first, at most 50) and
  calls `delete_tracker_record`, which only makes a delete card; confirming deletes the record,
  refused if it changed since (`base_version`). `init_db` drops the old `journal_drafts` and
  `tracker_drafts` tables.
  No typed yes/no. Totals: `transfer_to_tracker_question`
  ([tracker_question.py](backend/llm/graph/tracker_question.py)) has **no model
  call**: the router's period, category and unit pick records, SQL sums them per unit (units are
  never added together) and code writes the reply. Without a router category, the one category the
  message names is used, and a unit only if the message speaks of it. Records in several
  categories with none asked for are grouped by category, with "Total spent" across them. Its query travels in the `journal_query`
  state field. Logs with an amount go to trackers, not the journal: the router prompt says so, and
  code drops a journal hand-off made beside trackers unless the message says "journal"
  (`_amounts_not_journal`, logged as `journal->dropped`). With no amount in digits
  (`tracker_tools.has_amount`; dates and times do not count) it drops the trackers one instead
  (`trackers->dropped`), since trackers could only ask for it ("we rowed for an hour"),
  and keeps both if the message may change a record (`_CHANGES_A_RECORD`).
- **Books** (only while records lists the type: `RECORDS_BOOKS_ENABLED`; the library asks
  `books_enabled` at most once a minute per user, `book_question.books_on`, and picks
  `ROUTER_CONFIG_WITH_BOOKS`, which adds `BOOK_ROUTER_LINES`): `transfer_to_books` is a tool
  specialist ([book_tools.py](backend/llm/book_tools.py)) whose tools only make cards:
  `propose_book_record` (Save, Edit and Dismiss; the card's edits, `book_edits`, go through
  `Normalize` before `CreateBook`), `list_books` (ids, newest 50), `update_book` (an edit card,
  "Change book": Apply, Edit, Keep as is, old values struck out from `GetBook`) and
  `delete_book` (a delete card: Delete book, Keep). Edit and delete cards carry the book's
  version and save with `UpdateBook` / `DeleteBook`: a book changed or deleted since is refused
  (`RECORD_CHANGED`) and the card stays. Both need a listed `book_id` (`_CHANGES_BY_ID`) and are
  write tools, so Regenerate cannot make them; a regenerated `propose_book_record` of a book
  its message already saved (the journal's `source_hash` check; without an anchor, the same
  title in this chat among the newest 100) answers "Already saved" with no card, while a new
  message may draft it again (a reread). `transfer_to_book_question`
  ([book_question.py](backend/llm/graph/book_question.py)) has no model call and replies in fixed
  text (`📚 N book(s) finished in <range>:` and one `- *Title* by Author (day) ★★★★☆` line each,
  no stars if unrated, or `No books finished in <range>.`). A book transfer while books are off counts as unknown. The books specialist's text is held like trackers' (`HELD_AGENTS`): a change that changes
  nothing ("Dune already has rating 4") is refused with a reason (`TurnControl.book_errors`), and if
  the held text still claims a card, code shows "Nothing was changed. <reason>" instead
  (`nodes._release_card_text`, shared with trackers). A Stop during that call saves no partial text. A Save
  after books were switched off is refused ("Books are turned off.") and the card stays.
- **News** (only while `NEWS_FEEDS` is set: the router is offered `transfer_to_news` and
  `news_router_lines`, built from one phrase that names each feed read from its URL: a GitHub
  releases feed as releases, versions and announcements of `owner/repo`, any other feed as
  recent programming news and articles from its host. A request for the latest news or headlines
  with no topic also goes to news; other news or current-events questions, and anything asking
  to search the web, go to `transfer_to_web`): `transfer_to_news` is a tool
  specialist whose one tool, `search_news` ([news_tools.py](backend/llm/news_tools.py)), only reads.
  `latest=true` (the topic-less request) skips the query embedding and returns the newest stored
  articles whatever their age, the sources taking turns. Every news answer ends with a line code
  adds (`NEWS_SOURCE_NOTE` in `nodes.py`): from stored feeds, not live, say "search the web".
  Results are numbered across the turn (`TurnControl.news_sources`); the model cites `[n]` and
  never sees or writes a link. The news agent's text is **held** (`nodes._held`) and shown once,
  after `citations.render_citations` turned each known `[n]` into a numbered link whose title is
  the article (`[1](url "title")`, renumbered in the order cited), dropped unknown ones
  and stripped every other link (`Markdown.jsx` draws these as badges with a "Sources · N" pill
  that lists site and title), so a Stop during that call saves no partial text and the reply
  is not streamed word by word. Article text is data: the result says so and
  `looks_like_instructions` only logs a count. No stored match gives the note "No stored news yet."
  There is no code fallback from news to web: a misroute answers that note.
- **Documents** (only while `DOCUMENTS_ENABLED` is on and the user has at least one, asked each turn
  with a 2 s timeout, `document_tools.titles`; a failure means not offered). The router reads the
  newest 30 titles (`document_titles_lines`: quoted, cut to 100 characters, last in its prompt), so a
  question naming one goes there and not to the web. `transfer_to_documents`
  is a tool specialist with three read-only tools ([document_tools.py](backend/llm/document_tools.py)):
  `list_documents`, `search_documents` and `read_document` (in order, for summaries). An id must come
  from a result of this turn. Passages share the turn's numbering with news (`TurnControl.news_sources`);
  the link is `#doc-<document>-<passage>`, the one non-web address `citations.py` lets through, and the
  browser draws it as a button that opens the passage (`PassageDialog.jsx`, plain text). The text is
  held (`HELD_AGENTS`) and code writes three things: the citations; "I couldn't find that in your
  documents." (plus how many are still being indexed) when the turn's searches and reads returned
  nothing, whatever the model wrote; and `Based on pages 1 to 8 of 40 of "Lease".` when a document
  was only partly read. What it shows goes in `TurnControl.quoted`, so a quoted "ready to save" is
  not taken for a card claim. A question on a document's own subject that it does not answer still
  finds passages (no cut-off separates them, measured), so only the prompt makes it say so.
- **Extraction rules live in records:** journal, tracker and book fields go through
  `Normalize` (date words read in the user's timezone, never the future; tracker amounts must be
  digits written in the message; units and categories). `ListRecordTypes` publishes each type's
  tool schema; the library keeps static declarations, kept equal by
  `test_record_tools_come_from_list_record_types`.
- **Task snapshot** ([task_snapshot.py](backend/llm/graph/task_snapshot.py)): before the tasks
  specialist's first call, code runs `list_tasks` and shows it as a model call and its response
  right after the user's message (with Gemini's `skip_thought_signature_validator` signature;
  Gemini answers 400 to a model function call that does not follow a user turn or a function
  response, seen live when it came before the message; test fakes skip it with `is_snapshot`),
  so task questions use current data, not earlier replies. It lives on `TurnControl.task_snapshot`
  only (never state, history or a checkpoint), its ids count as listed, it is logged as `Tool
  list_tasks`, and a failed read gives the model "Could not load your tasks right now."
- **Task list** (`transfer_to_task_list`, `show`: pending, completed or all;
  [task_list.py](backend/llm/graph/task_list.py)): no model call. Code writes one sentence and
  a `[[tasks:<show>]]` line; the browser strips it and draws a card from the live
  `GET /api/tasks` (`TasksCard.jsx`, the sidebar's chips and groups), so an old reply shows the
  tasks as they are now. The marker is removed from the history the model reads
  (`without_task_cards`). Changes and questions about particular tasks stay with `tasks`.
- **Web search** (`transfer_to_web`, at most once per turn; [web.py](backend/llm/graph/web.py)):
  not a tool loop. The router gives the question and up to three `queries`. Code reserves the
  Tavily credits, runs the searches together, reads the best four pages whole
  ([web_search.py](backend/llm/web_search.py): `search_all`, `pick_pages`, `extract`) and numbers them
  as sources ([web_evidence.py](backend/llm/web_evidence.py)). One Gemini call with **no tools, history
  or memories** (`web.txt`) writes a connected Markdown answer with `[n]` marks, as JSON; if it says
  the pages do not answer, one more round searches again. So does code
  (`web_check.newer`) when the question asks for the latest and a page names a successor to the version answered. [web_check.py](backend/llm/web_check.py) then
  checks each sentence with a number, date, name, quotation or command against its sources
  (`problems`; one with no mark uses the next mark in its paragraph or table), one repair call
  (`web_repair.txt`) returns only the numbered parts to change (`web_check.parts`, `replaced`), and what still fails is removed (`without`). It does not
  check meaning (a dropped "not" can pass). `render` turns marks into links (`[1](<url> "page title ·
  date · unconfirmed")`), only to the search's own URLs, and strips every other link. At most 3 Gemini calls
  and 6 credits, plus one more try of a writer call that failed. Not after a
  429: then the reply says the assistant is busy or at its limit for today (`BUSY`, `DAY_LIMIT`), not that
  search failed. A refused call is logged with its code and limit (`code=429 limit=day`,
  [gemini_errors.py](backend/llm/gemini_errors.py)). Time limits: 60 s in all, 25 s for a second round, 12 s for a repair. Questions
  about recent events get a Tavily `time_range` (`time_range_for`) and dated citations. Sites outside
  `WEB_SEARCH_TRUSTED_DOMAINS`, and forums under listed ones (`is_trusted`), are labelled unconfirmed.
  Keep it that way: pages are untrusted, raw results must stay out of graph state, history and logs,
  and nothing from those calls is streamed; the browser only gets `status` events (see Events).
  Failures give a fixed reply and do not fail the turn. `looks_like_instructions` only logs. Each step logs
  `Web outcome=… queries= pages= credits= rounds= problems= removed= repaired= ms= search_ms= read_ms=`.
- **Weather** (only while `WEATHER_ENABLED` is on; [weather.py](backend/llm/weather.py),
  [graph/weather.py](backend/llm/graph/weather.py)): `transfer_to_weather(place, day)` has no model call.
  Code finds the place and reads the forecast from Open-Meteo and writes the reply with a credit link
  (its terms ask for it; free for non-commercial use only). A day outside the 16-day forecast goes to
  the web node. No place, an unknown place and an outage get fixed replies. The place comes from the
  conversation, never a memory (prompt only). httpx logs request addresses, so a filter cuts their query.
- **Checkpointer** (always on): the graph state is saved per conversation, thread
  `"<user_id>:<conversation_id>"`, by `SqlCipherSaver` ([checkpoint_store.py](backend/chat/checkpoint_store.py))
  in the encrypted database. Apart from pending record proposals (see Record proposals) it is a
  record of the latest turn, **not** a source of truth:
  image and PDF bytes are stripped before saving (`strip_images` in `checkpoint_store.py`); `turn_input` resets every field each turn and the model input is still rebuilt from SQLite, so
  edit, regenerate, Stop and drafts are unaffected. Only the latest checkpoint is kept. Deleting a
  conversation or user cascades; deleting a note, task or memory drops that user's checkpoints
  except threads parked at an interrupt (the web app's delete routes call chat's
  `ForgetUnparked`, `checkpoint_store.forget_unparked`). Turns with no conversation are not saved. Inspect with
  `scripts/show_conversation_state.py <user_id> <conversation_id>`.
- `app_context` (Gemini client, `TurnControl`) stays in `configurable`: LangGraph copies only plain
  values from it into checkpoints (tested). Per-turn fields: "first call of an agent" is
  `agent_calls == 0`, not "no messages".

- Google GenAI is called directly. LangChain messages exist only for `ToolNode` ([adapter.py](backend/llm/adapter.py)).
- Limits: 5 tool rounds, 8 calls per round, run one after another. Calls over either limit get
  an error result instead of running (`graph.py`); once the rounds run out the next call has no
  tools. If a refused change never runs, the reply ends with a fixed warning (`closing_text`); a
  refused list or search adds a line only when no rounds were left (`reads_cut`). Gemini requests have a 60 s
  timeout and 2 attempts: the SDK retries HTTP 503, and `stream_model_call` retries a timeout
  that streamed nothing yet (the web and journal-question readers do not).
- Every model call streams, on the async client (`app_context["gemini_aio"]`) via `run_turn_async`
  in [runner.py](backend/llm/runner.py). Text after tool rounds is separated from earlier
  text by a blank line.
- A reply the model did not finish gets a visible "cut off" or "stopped early" note.
- A reply that points at a card ("on the card", "… ready") when the turn made none (no touched
  proposal, no delete card) ends with a fixed note (`closing_text`: `NO_CARD_NOTE`, or
  `NO_CARD_ON_REGENERATE`, since Regenerate cannot change or delete). Seen live on a
  regenerated book change. The claim itself has already streamed, so it stays.
- **Change lines:** the model cannot see a card, only a tool's result, so code writes what each
  write tool did ([change_lines.py](backend/llm/change_lines.py), `for_tool`): `dispatch_tool_call`
  adds `changes` to the result of every add, update, complete and draft for notes, memories, tasks,
  journal entries, books and tracker records (old value to new: `Task "Pay rent": deadline … → …`;
  a note's text is never copied, only "text changed") and keeps them on `TurnControl.changes`;
  `closing_text` ends the reply with them as a `- line` list (repeats once, at most 8 then "and N
  more changes", written only when a reply finishes, so a failed turn adds none). A task update's status is "📅 Task updated" if its title
  changed, else "📅 Task deadline updated" (`task_status`; the browser accepts both). Deleting a note,
  memory or task and every delete-all add no line (their fixed reply names what the card removes).
  The shared prompt says to write one short sentence, not to list them, and never to answer only
  "updated". A new write tool needs a branch in `for_tool`.
- A router or agent call that brings no text and no tool call is made once more
  (`stream_model_call` in `nodes.py`; not for a blocked prompt, not after Stop). If it is still
  empty, that part answers with the fixed `EMPTY_REPLY`, which is saved like any reply, instead of
  failing the turn. Each empty try is logged with its finish and block reasons and part counts,
  never text.
- The system prompt is [prompts/system_prompt.txt](backend/llm/prompts/system_prompt.txt), read
  once at startup into `SYSTEM_INSTRUCTION`; the service will not start if it is missing or empty.
- [gemini_chat.py](backend/llm/gemini_chat.py) is still canonical for tool declarations,
  argument validation and `dispatch_tool_call`. Its sync `run_turn` is not used by the
  app (the app uses `run_turn_async`).
- **Cards under a reply** wait for the reply's first text (`showChanges` in `Thread.jsx`; Stop or an error
  shows them at once): an added memory, note or single task gets a card with Edit and Undo
  (a delete; `SavedCard.jsx`). `update_note`, `update_memory` and `update_task` return what they replaced
  (`before` from the same transaction, so a retried key answers the original). `dispatch_tool_call`
  puts browser-only fields (`{"undo": ...}`, a saved note's `content`) in `ToolExecutionResult.browser`;
  the wrapper adds them to the streamed `tool_result` only, never to what the model reads. Cards stay
  after Stop or an error, since tool writes do. After an error on a new message (nothing saved, the
  text goes back to the input) the error notice comes first, then a caption naming that message
  (`failedPrompt`), then its cards, so they do not look like the previous reply's. The card (`UndoCard.jsx`) writes the old values back through the
  sidebar's PUT routes (a task gets its exact old UTC time) as a compare-and-set: the body's
  `expected` is the card's `undo.after`, and records (`check_expected` in `items.py` and
  `tasks.py`, in the write transaction) refuses with `FAILED_PRECONDITION` (HTTP 409) if the item differs or a task is done
  since. The card then shows "It was changed since, so it was not undone." with no Undo (a bulk
  row: a "Could not undo task:" notice). A sidebar edit sends no `expected`, so it still wins. An update that changed
  nothing has no card. Deleting an item also blanks `before` in stored retry records.
  **Lasting cards:** a completed reply keeps its update cards (`turn_creates.CHANGE_CARDS` in
  records; `turns.change_cards` turns a bulk `create_tasks` revision into single `update_task`
  cards) in records' `reply_changes`, stored right after chat saves the reply
  (`StoreReplyChanges`, keyed on the request; a failure loses only the cards, logged).
  `GET /api/conversations/{id}` gives each message its `change_cards` (from `ListReplyChanges`) and `ChangeCards` in `Thread.jsx` renders them with `UndoCard`; after
  a reply ends and the reload succeeds, the browser drops only the live undoable cards and bulk
  `updated` rows that match a stored card (update kind, item id, `undo.after`;
  `withoutStoredChanges`), so a change shows once and one the server did not store (a stopped
  reply, a task ticked since) keeps its live card.
  A card is kept only if the item still equals `undo.after` (a task also not done), one per item (the
  newest wins), and every write that changes or deletes a note, memory or task drops its rows
  (`drop_reply_changes` in records); the Undo itself is compare-and-set (above), so it never writes back
  stale values, from a live or a lasting card, in any tab. Regenerate keeps the
  message id, so the cards stay. An edit moves the cards of the replies it removes onto its new
  reply (their changes still stand; `MoveReplyChanges`, while a regenerate's removed replies drop
  theirs, `DropReplyChanges`). A corrupt `card_json` row is skipped
  with a WARNING, so the conversation still loads. A repeat create of an item the user changed since (edited, or a
  task ticked done) returns its current values and the browser part gets `changed_since`: `SavedCard`
  shows Edit and no Undo, and a bulk row has no Undo and Undo all skips it.
- Tool dispatch: graph → wrapper in [tools/wrappers.py](backend/llm/tools/wrappers.py)
  → `dispatch_tool_call` → the data port (`RemoteData` → records' `items.py` / `tasks.py`). Argument errors and
  unreadable deadlines go back to the model; any other exception fails the turn (`handle_tool_errors=False`).
- A change or delete by id (`_CHANGES_BY_ID`) runs only with an id that a list, search or create
  result gave in the same turn (`TurnControl.seen_ids`); otherwise the model is told to list first.
  History has no ids, so "remove no 5" is a list position (seen live: `delete_task(task_id=5)`).

**Context and memory:**
- History is saved message text only. Earlier tool calls and results are not replayed.
- The oldest turns are dropped to fit `GEMINI_MAX_INPUT_TOKENS` (default 24000), using repeated
  `count_tokens` calls (`bounded_contents_async` on the chat path; `bounded_contents_sync` remains for the legacy
  `run_turn`; both share one search helper). There is no summarization.
- The **router reads the user's memories** each turn (`supervisor.memories`, `memory_lines`: the
  newest 50, 500 characters each and 10,000 in all, quoted, a cut one ending in "…"), because it answers
  general questions itself and has no memory tool (a saved peanut allergy was ignored). `MEMORY_RULE`
  stands beside the list, last in the prompt: further up the model did not follow it (seen live).
  Specialists do not see them: the router puts one they need in its instruction, never in a web
  search's. A read that fails or takes over 2 s means none are listed. Saving only when asked is enforced by the prompt, not the code.
- **Memory check** ([memory_check.py](backend/llm/graph/memory_check.py)): the prompt alone did not stop
  "Pad Thai with crushed peanuts" for a peanut allergy. If a saved memory names an allergy, diet,
  illness or medicine (`_LIMITS`, words only) and the message is more than a greeting, the router's
  direct answer is held; `judge` (JSON, no tools, sees only the message, the reply and those
  memories) finds a conflict, one rewrite follows and is judged again: 2 Gemini calls, 4 with a
  rewrite. Nothing fits: a fixed refusal. A check that fails: the text plus "I couldn't check this
  against your saved memory". A Stop meanwhile saves no text. Text beside a hand-off is dropped. A web
  answer about food, health or safety ends with "This was not checked against your saved memory"
  (`TurnControl.unchecked_memories`). The log has `Memory check outcome=<ok|rewritten|refused|unchecked>`.
- `search_memories` combines vector and keyword search and falls back to keywords if embedding
  fails. Keyword search for memories and notes matches individual words and ranks by how
  many match.
- The system prompt includes the user's current date and timezone.
- **Create keys** (`_create_key` in `gemini_chat.py`): `turn:<hash of [conversation_id, anchor,
  create_seed, name]>:<slot>`. The slot is the Nth create of that tool in the turn (`create_tasks`
  entries count as `create_task`); identical arguments in one turn reuse the key they resolved to
  (`TurnControl.create_keys`); a refused call uses no slot. Records' `TurnCreate`
  (`turn_creates.run_turn_create`) decides in one
  transaction: (1) a slot of this turn and tool that stored the same values, whose item exists
  and was not returned this turn (`TurnControl.claimed_items`), is returned as it is, or with its
  current values and a browser-only `changed_since` (no Undo) if the user changed it since; (2) else
  the slot's item is revised, only if it exists, is not claimed and the user has not changed it
  since (stored fields equal the current ones; a task also not done). A revision is an update:
  the result has the update tool's status ("📝 Note updated", "🧠 Memory updated", "📅 Task
  deadline updated"; `create_tasks` lists it under `updated`) and a browser `undo` with `before`,
  so the chat shows an `UndoCard` (`undoKind` in `chatStore.js`); (3) else a new item at the next
  free slot, a normal add. Deleting an item drops its turn keys. Seeds live in `turn_seeds`
  (`db.turn_keys`, `db.turn_seed`): mode `message` seeds from the prompt text and attachment ids,
  so a different message on the same anchor gets new keys; edit and regenerate reuse the stored
  seed. A message that resends a stopped prompt exactly (`db.create_anchor`: the last two messages
  are that user message and its stopped reply, claim kind `stopped` with `user_message_id`) keys
  its creates on the stopped turn's anchor, and stores an alias (`create_anchor`) so edit and
  regenerate of it do too.
- List and search tools return at most 50 items, with content cut to 2,000 characters.
- `create_tasks` adds up to 50 tasks (`MAX_BULK_TASKS`) in one call; a longer list saves
  nothing. Each task is its own transaction with the same retry key as a single
  `create_task`, so it is deliberately not in `CREATE_TOOLS`. Its result lists `added`,
  `failed` and `repeated`; the browser builds the summary card from it, with Undo per added task
  and Undo all (deletes, one by one, stopping at the first failure).
- **Sidebar library:** a tab row at the top of the sidebar (`components/library/`) lists chats,
  notes, tasks, journal entries, tracker records (with this month's totals per unit, in the user's
  timezone) or memories, from `GET /api/notes`, `/api/tasks`, `/api/journal`, `/api/trackers`,
  `/api/memories` (`state.library` in `chatStore.js`). A section loads when first opened and
  reloads after a reply whose tools changed it (`SECTION_FOR_TOOL`), after a reply to a message
  sent while a journal card was pending (a typed `yes` confirms it with no tool call), after a
  confirmed card (`SECTION_FOR_CLEAR_CARD` for delete-all cards), and after its own writes. Notes,
  journal, tracker and book lists are paged (20, "Show more"). Every row has the same shape (`ItemRow`):
  its title opens it, a trash button on the row deletes (after a dialog), and Edit is inside the
  open item; a task's checkbox sits in front, and its meta lines are `Added <day>` (`created_at`, UTC, shown in the task's timezone) and, if it has one, `Due …`. Notes, memories and tasks can be edited
  and deleted with no version, so the last write wins (`PUT /api/notes|memories|tasks/{id}`). A task
  edit sends its deadline only if the user changed it (`UpdateTask` `keep_deadline`; the model's
  `update_task` tool sends a new title, a new deadline or both, and a blank deadline beside a title keeps the
  deadline: Gemini may fill it in). Ticking a task marks it done; unticking reopens it
  (`ReopenTask`), queueing its reminder again only if that is still ahead (idempotency key per
  click). The chat's cards for added items also have Edit and Undo (see Agent). Journal entries, tracker records and books can be edited
  or deleted with the `version` they were listed with (`update_entry_checked` /
  `trackers.update_record` / `books.update`, a hash of the fields for trackers and books): a stale version raises `db.StaleVersion` (`FAILED_PRECONDITION`,
  HTTP 409, and the browser reloads the list), an edit already applied succeeds (safe retry), a
  missing item is 404. These routes are
  the user's own action; the model still cannot reach them.
- **Usage page** (admin only): `ADMIN_USER_IDS` (web app; ids from `/api/me`, which also
  adds `is_admin: true` for them, as does login) shows a sidebar button and `GET /api/admin/usage?days=` (404
  to anyone else). It joins auth's `ListUsers` (token only; `users.last_seen` moves with session
  activity) with chat's `GetUsageReport` (token only, the one chat read that spans users): counts
  per user per Pacific day from `turn_usage`, which `TurnRunner` writes with `RecordTurnUsage`
  after every turn that made a model call (failed and stopped too), plus `web_searches`. Of the embedding calls
  only the documents' are counted (rag's `embed_usage`: `count` for indexing, which the daily limits use,
  and `questions`; `documents.embed_calls` for each document), not those for notes, memories, journal
  or news. **Cost** is an estimate: the days' tokens at the present `GEMINI_MODEL`'s paid price
  ([prices.py](backend/orchestrator/prices.py); a model not listed there shows none), cached tokens (`tokens_cached`, part of
  `tokens_in`) at their lower one, without embeddings or web searches. No message or title ever reaches it. It also shows each background worker's
  last good pass (`app.state.workers`, `last_success`: null is switched off, 0 none yet) and, while
  documents are on, documents and document embeddings per user and the day's embeddings (rag's `DocumentUsage`, token only;
  the page still answers without that service).
  `POST /api/admin/users/{id}/block` (not an admin) sets chat's `blocked_users` (token only).
- **Tracing** (off unless `TRACING_ENABLED=1`; plan `docs/superpowers/plans/2026-12-25-observability.md`): each
  chat turn is one Langfuse trace, a chat one session. [spans.py](shared_common/common/spans.py) records
  (`recording`, `step`, `begin` in a generator, `score`, `aside` for work that outlives the turn) and does nothing
  outside a recording. The hooks are shared, so **a new agent, tool, model call or RPC needs no tracing code**:
  the metered Gemini client (`usage.py`, named by `flow.py`), the tool wrapper, `_add_node` in `graph.py`, the
  channel interceptors ([rpc_spans.py](backend/orchestrator/rpc_spans.py)) and `InternalInterceptor`. A phase inside a
  service gets `with spans.step("name"):`; the caller asks with the metadata `x-steps: 1` and the steps come back in
  the reply's trailing metadata, so no service sends anything. A new outside API gets a `step` too.
  A value is kept only if its name is in `ATTRIBUTES` or `SCORES` and it is a number or a code with no spaces:
  add a new name there, never a value a user or the model wrote. `TurnRunner.trace` opens the trace before the
  session check; naming a chat is its own trace. [tracing.py](backend/orchestrator/tracing.py) sends (one thread, a
  queue of 200, batches of 10 every 5 s, dropped and never sent again) and hashes the conversation id with the key;
  each trace has the log's trace id as `log_trace`. Tests fail if a graph node or model call goes round the hooks, or
  if marker text reaches the stand-in Langfuse (`tests/orchestrator/test_traced_turns.py`). Not traced: background
  workers, card answers, sidebar routes. The free plan has 50,000 units a month, and every trace, span and score is
  one: a plain answer is about 33 (measured 2026-12-25), so roughly 1,500 turns. That is why steps inside a service
  under 10 ms are left out (`QUICK_SECONDS` in `spans.py`; the call they belong to is). Memory in 512 MB, three runs each way: 1 to 2 MiB more
  after 30 turns, the same peak (402 to 410 MiB of the programs' own; 405 to 418 without).
- **Health line** ([health.py](backend/orchestrator/health.py), `HEALTH_LOG_SECONDS`): each program's own memory, turns
  running, uploads and document passages waiting. Under Compose it sees only the web app's memory.
- **Daily limit and blocking:** after `GetTurnContext`, `TurnRunner` calls `ReserveTurn`, which
  in one transaction refuses a blocked user or one at `DAILY_MESSAGE_LIMIT` (default 30, `0` off,
  admins exempt, Pacific day) and else counts the message; the refusal is a
  `FAILED_PRECONDITION` with the text the user reads. Edit and Regenerate count; a turn that
  fails after this still counts. If the check itself fails the message goes through. Card
  answers, sidebar edits and news embeddings are not limited.
- **Passwords:** no email, so no reset link. `POST /api/password` (auth's `ChangePassword`,
  token only) ends the user's other sessions; 10 tries per 15 minutes per account. An admin's
  `POST /api/admin/users/{id}/password` (auth's `ResetPassword`; not for an admin account) returns a
  random temporary password once and ends every session. Changing it afterwards is not forced, and
  a locked-out admin needs server access.
- **Paste and drop:** files pasted into the message box (`pastedFiles`, `Composer.jsx`) or dropped anywhere
  in the window (`FileDrop.jsx`) go through `uploadAttachments`; on the Documents screen a drop goes
  to `uploadDocuments`. A paste that carries both HTML and text stays text (copied cells bring a picture).
- **Documents screen:** a table (`DocumentsPanel.jsx`) that narrows by its own width (container queries).
  Opening it drops the old list and shows placeholder rows until the first answer; a spinner turns
  while a document's status will still change (`isWorking`).
- **PDF viewer** (`PdfViewer.jsx`; [pdf.js](frontend/src/pdf.js) is the only file that imports `pdfjs-dist`,
  loaded when a PDF is first opened): pages are drawn on canvases, only those near the screen, with no
  links, forms or scripts from the file. `vite.config.js` copies the library's fonts and maps to
  `/pdfjs/`. Tests mock `pdf.js` (jsdom cannot draw), so check a change in a real browser.
- **Closing News and Documents:** clicking the open one's button again, or its close button, goes to a
  new chat (`closeNews`, `startNewChat`); News also returns the sidebar to the chats.
- **News tab** (read-only; shown while `NEWS_FEEDS` is set, which `GET /api/news` reports as
  `enabled`, like books): the stored articles newest first, paged, each row (title and preview on
  up to two lines, source name and day) opening to its text
  (plain text nodes, never HTML or Markdown) and an "Open article" link for `http`/`https` URLs.
  With two or more stored sources, chips (All and each, with counts) filter the list
  (`?source=`, the article's `source`, which is the feed's own title; "Release notes from x" shows
  as `x`; filtered and counted in `ListNews`), and a chosen source that was purged falls back to
  All. The status line shows the last run day and indexed count (with one source also the
  sources' names from `feeds` and the stored count; `ListNews` counts a
  vector as indexed only if it matches the article's current text). The route sends the sources'
  short names (`news_subjects`, and `feed`, the same joined, for older browsers), never a feed address. No edit, delete or refetch, and no
  `SECTION_FOR_TOOL` entry: the chat only reads news.
- Chat titles come from the first message (`conversation_title_from_message`): a long one is cut
  where a phrase ends (a comma or a joining word) or else at a word, with "…".
  After the reply is saved, `TurnRunner._name_chat` replaces it in the background with a name from one
  small Gemini call ([chat_title.py](backend/llm/chat_title.py), no tools, history or memories; counted in
  the usage page, not in the daily message limit), and the socket event `title` tells the open pages. Only a
  title made from a message is replaced, once (`conversations.title_pending`, `NameConversation`); chats
  from before that column keep theirs. A greeting makes no call, and a chat with no subject yet is tried
  after each of its first 3 messages (`NAMING_TRIES`). A failure keeps the first title.
- A task deadline given as a day only is set for 9:00 AM, and its `due_at_local_display` ends
  with "(no time given)" (`NO_TIME_GIVEN` in `gemini_chat.py`), so the reply and card say so.
- Sidebar conversation search matches **titles only** (`search_conversation_titles`, case-insensitive
  substring, at least 4 characters). The browser searches as the user types, after a 300 ms pause,
  and keeps the 5 most recent searches per user in `localStorage`.

### Persistence and background work

- Schema and migrations live in `init_db()`. There is no version table. `turn_seeds` holds each
  turn's create seed and a nullable `create_anchor` (see Create keys).
- **Chat's old item tables** (`items`, `item_vectors`, `item_embedding_jobs`, `tasks`,
  `task_reminders`, `push_subscriptions`, `reply_changes`) are still created by `init_db` but no
  code reads or writes them (`test_chat_has_no_sql_on_item_tables`): records copied them once
  (`legacy_import.migrate_items`, through `RECORDS_IMPORT_FROM`). Drop them one release later.
- **Records' database** (`RECORDS_DB_PATH`) holds notes and memories (`items`, `item_vectors`,
  `item_embedding_jobs`), `tasks`, `task_reminders`, `push_subscriptions`, the lasting Undo cards
  (`reply_changes`: `message_id` names chat's message without a foreign key, so the web app moves
  and drops them, see Cards under a reply), `api_idempotency` (item and task writes, chat's runner
  moved over, turn keys included), `journal_entries` (+ `journal_vectors`, which
  the web app's embedding worker fills through `UpsertJournalVector`), `tracker_records` + 1–3
  `tracker_amounts` (one per unit, exact hundredths in `amount_x100`), `books` and
  `idempotency_keys` (every write takes a key; a retry gets the first answer). Pending journal,
  tracker and book changes are record proposals in chat's graph state (24 h, never summed).
  Chat keeps only `journal_questions` (per-chat paging state). The old chat tables
  (`items` rows of kind `journal`, `journal_details`, `tracker_records`) are copied once, keeping
  ids, by `scripts/migrate_records.py` or `RECORDS_IMPORT_FROM` on records' start (a second run
  is refused), and are dropped one release later. A record keeps its chat id without a foreign
  key, so deleting a chat keeps its records and drops its pending proposals (the checkpoint
  cascades).
- **News tables** (`news_articles`, `news_vectors` with `chunk_no`, `news_runs`, in records) hold
  public articles shared by all users, so they have **no `user_id`**: the one exception to scoping
  every query. Only token-only RPCs write them (`UpsertNewsArticles`, `NewsVectorsNeeded`,
  `UpsertNewsVector`, `ClaimNewsRun`, `PurgeNews`; natural-key upserts by URL and content hash, no
  `idempotency_keys`, since the worker has no user) and `SearchNews` and `ListNews` (the sidebar) only read. A changed text
  drops its vectors; a vector for an old hash is refused. `NewsWorker` (web app, one pass per 60 s)
  claims the local date (`ClaimNewsRun`), fetches each feed (one failing does not stop the
  others), stores the newest `NEWS_MAX_ARTICLES_PER_RUN` of **each feed**, purges by fetch time, then embeds pending articles up to
  `NEWS_MAX_EMBEDS_PER_DAY`; a failed embedding ends the pass and a failed fetch waits for tomorrow.
  `NEWS_FEEDS` accepts up to three feeds (`MAX_FEEDS`; a repeated URL is read once); the app
  refuses to start with more.
- A `Create*` in records refuses fields that did not go through `Normalize` (it normalises
  again and compares): the tools call `ports.records().normalize(...)` first.
- Notes and memories share one `items` table with a `kind` column, one embedding job queue and one
  vector table, `item_vectors` (deleted with its item by cascade). Search compares the query with
  every one of the user's vectors in memory (NumPy); there is no vector index. Chat messages are
  not embedded. Embeddings have `EMBEDDING_DIMENSIONS` (768) values
  ([embeddings.py](backend/llm/embeddings.py)). Startup does not re-embed items whose vector has another
  size, so changing it leaves them to keyword search until edited. Compare sizes with
  `scripts/measure_memory_search.py --live --dimensions <n>`. All their SQL lives in
  records' [items.py](backend/records/items.py). Every items query filters by `user_id` **and** `kind`. Model tools, RPCs and the
  HTTP API still treat them as separate.
- **RAG's database** (`RAG_DB_PATH`) is the source of truth for documents: `documents`,
  `document_chunks` (text, a copy of the vector, whether Qdrant has it) and `embed_usage` (the daily
  counts, so a restart keeps them). With `QDRANT_URL=:memory:` (Render) there is no
  Qdrant: `StoredIndex` ([index.py](backend/rag/index.py)) compares the vectors in `rag.db`, and the Qdrant library
  is not loaded. Uploaded PDFs are kept in a second file (`RAG_FILES_DB_PATH`, `rag-files.db`, table
  `files` by document key; [files.py](backend/rag/files.py)) with its own backup, since a backup sends a
  whole file and indexing changes `rag.db` on every pass. It must never stop a document from being
  searched: any failure there is logged and only removes View (`has_file`). Text files are not kept.
  **Tables and page columns** (`docs/superpowers/specs/2026-12-24-document-tables-and-columns-design.md`): a page becomes
  `Text` and `Table` blocks (`blocks.py`); a table is stored as a pipe table in a passage's `text` (no schema of its
  own), cut between rows, each passage with the caption and column names, and `passageTable.js` reads it back for the
  source dialog: change the form in both. Rule for `layout.py`: a table or a join that is not certain is refused, since plain
  text is right and a value under the wrong name is not; test a change with the random tables in
  `tests/rag/test_layout_rules.py`. Every PDF is read in a child process (`python -m backend.rag.read_pdf`): no
  secrets in its environment, 256 MB of address space, 100 s, its answer capped and checked, and its failures logged by a fixed
  cause. The service itself must import no PDF parser (tested). A page the rules fail on, or that would lose a character, is read by
  pypdf (`plain` in the log). `evaluate_documents.py tables` checks 24 cells and sentences with no API call.
  **Pages that are pictures** (a `Picture` block: under 50 characters of text, half the page covered; `read_pdf.is_picture`) are not
  read, only counted (`documents.picture_pages`; 0 for documents from before the column and with `DOCUMENT_LAYOUT=0`). The Documents
  screen says "2 of 9 pages not read: pictures", and code adds it to the "couldn't find that" reply.
  **Replace** (`documents.replace`): the new version is a hidden row (`documents.replaces`; every list,
  count and search must filter it, `_SHOWN`) with a new id. Unchanged passages copy their vectors; its
  points reach the index only once all are embedded; `mark_indexed` then swaps the two in one
  transaction (`_take_over`). `replaced_documents` keeps old ids, so an old source says "replaced". The
  title follows the new file's name only if the old title is still a file name (`_title_after_replace`). A
  document that is not `ready` is replaced at once. Qdrant's collection
  `document_chunks` holds vectors, point ids, the user id and a random document key, never text or titles.
  `IndexWorker` embeds up to 15 passages every 20 s, users taking turns, within
  `DOCUMENT_USER_EMBEDS_PER_DAY` and `DOCUMENT_MAX_EMBEDS_PER_DAY`, and at start or after a Qdrant
  error compares the two and refills or cleans Qdrant with no Gemini call. Search merges vectors and
  keywords; without Qdrant or Gemini it uses keywords with a lower cut-off.
- Attachments (PNG, JPEG, PDF) live in the `attachments` table (`attachments.py`): the bytes are a
  BLOB, `pages` holds a PDF's page count (NULL for images), a message delete cascades, and a row with no `message_id` is an unsent upload. Quotas are per user
  and global (`ATTACHMENT_*_QUOTA_BYTES`). Unsent uploads older than `ORPHAN_TTL_SECONDS` and any
  file older than `ATTACHMENT_RETENTION_DAYS` are purged at startup, login and upload. Freed
  pages are reused but the file does not shrink. Backups include the file bytes, so they grow too.
  gRPC messages are capped at 8 MiB on both sides. The `mime` CHECK constraint cannot be altered
  in place, so `create_tables` rebuilds a pre-PDF table (rows, ids and the id counter kept) when
  its SQL lacks `application/pdf`. `inspect_pdf` counts pages with `pypdf` (rejecting encrypted,
  unreadable and over-`MAX_PDF_PAGES` files) before the write transaction opens.
- Each database function opens its own connection. The SQLCipher key is derived once per process
  and file, then reused as a raw key (`get_connection`).
- Chat purges expired delete cards, its own old retry records and stale files hourly and at
  startup; records purges retry answers older than 7 days at startup (`store.purge_old_answers`);
  auth purges its sessions. Deleting notes, tasks or memories blanks their text in records' retry
  rows.
- The orchestrator's [embeddings_worker.py](backend/orchestrator/embeddings_worker.py) and
  [reminders_worker.py](backend/orchestrator/reminders_worker.py) work records' job tables
  (leases and retries) through token-only RPCs: `ClaimEmbeddingJobs` / `StoreEmbedding` (as the
  item's user) / `FailEmbedding`, and `ClaimDueReminders` / `AckReminder`.
- Backups go through [s3_store.py](backend/s3_store.py), a small S3 client on the standard library: boto3
  costs each service about 25 MB (`BACKUP_S3_CLIENT=boto3` goes back to it, for one release). On Render they
  are the only lasting copy, so: only `NoSuchKey` means "no backup", every other failure at start stops the
  service, and a download counts only with every promised byte (`http.client` reports no error for one cut
  off) and, if stored, its hash. `tests/s3_stand_in.py` is a local S3 server for tests.
- [db_backup.py](backend/db_backup.py) runs only if `BACKUP_S3_BUCKET` is set (default every 60 s),
  in each service for its own file (`app.db.enc`, `auth.db.enc`, `records.db.enc`).
- Sessions live in the auth service. They end after 15 minutes without activity
  (`SESSION_TTL_SECONDS`) and 7 days after login at the latest (`SESSION_MAX_LIFETIME_SECONDS`, the
  cookie's `SESSION_MAX_AGE`). Activity is any service call: the web app's `SessionStub` calls
  `AuthenticateSession` first (`store.get_session_user` moves the end, at most once a minute); the
  socket's per-frame check and `/api/me` use `ValidateSession` (`get_session_identity`), which only
  checks, so an idle open tab is signed out.
- Chat keeps a local `users` row per user id (`local_users.ensure` on each call: inserted on first
  contact, timezone followed). Its tables point at it; it holds no password.
- Browser timezone names may be old aliases (e.g. `Asia/Katmandu`); the `tzdata` dependency supplies them.

## Invariants

Preserve these when changing code:

- Run exactly **one** web app process. Running replies, sockets, rate limits and WebSocket tickets
  are held in memory.
- Only the web app calls outside APIs (Gemini, Tavily, Open-Meteo, Web Push, Langfuse), with one exception: `backend/rag`
  calls Gemini for embeddings and Qdrant, nothing else. The other services import no outside client
  (`test_services_import_no_outside_client`) and sit on an `internal: true` network in Compose;
  every service's own S3 backup (`backend/db_backup.py`) is allowed.
- Run one RAG process (its worker and daily counts assume it). Qdrant holds no text, and every hit is
  looked up in `rag.db` for its owner and status before it is used.
- Each service alone touches its own database: auth the users and sessions; records the notes,
  memories, tasks (with reminders and push subscriptions), lasting Undo cards, journal, tracker
  records and books; chat the conversations, attachments, drafts, checkpoints, turn markers, delete
  cards and web-search quota; rag the documents. No service calls another service (callers of records
  hand in vectors; `test_chat_calls_no_other_service`): the web app joins them.
  No service imports another, and the orchestrator imports no service (`tests/test_layout.py`).
- Attachment queries are scoped by `user_id`; another user's id returns `NOT_FOUND` (404), never
  403. The upload route reads a bounded body (`_bounded_form`) and checks magic bytes, never the
  client's type or file name. A PDF is only ever served as an `attachment` download under a name the
  server generates, with `Content-Security-Policy: sandbox`, never inline from our origin (documents
  too: the viewer fetches the bytes and draws them itself).
- Scope every user-data query and vector search by `user_id`. The exceptions: the admin usage
  report (counts only, token-only RPCs behind `ADMIN_USER_IDS`), and the news tables
  (public, shared articles): only token-only RPCs write them, the model's tool only reads. Tool calls take it from server
  context, never from model arguments.
- RPC access is default-deny ([internal_auth.py](backend/internal_auth.py)). Services trust only
  the orchestrator: `x-internal-token` (`INTERNAL_SERVICE_TOKEN`, compared in constant time) and
  the user it names (`x-user-id`, `x-user-tz`). Chat never sees a session token. Only auth's
  Register, Login, Logout and ValidateSession are public; its AuthenticateSession,
  SetUserTimezone, ListUsers, ChangePassword and ResetPassword need the token. Client- and bidirectional-streaming RPCs are refused.
- Writes that can be retried need an idempotency key (records' `store.write` and
  `items.run_idempotent`; chat's `run_idempotent_request` for attachments).
  A tool that creates an item also goes in `CREATE_TOOLS` (`gemini_chat.py`).
- Clearing all notes, tasks, tracker records, memories or journal entries, and deleting one note,
  task or memory, happens only when the user presses Delete all / Delete on a card
  ([clear_cards.py](backend/chat/clear_cards.py)). The tool only records a pending request
  (`pending_confirmations`, 10 minutes, single use) and the card is confirmed over an authenticated
  HTTP route the model cannot reach ([orchestrator/clear_cards.py](backend/orchestrator/clear_cards.py)):
  chat names the card's key (`ClaimClearCard`), records deletes under `clear:<key>` (a retry
  deletes once), chat uses the card up (`FinishClearCard`). `scope` narrows it and is stored with it:
  a tracker category for a delete-all (one card per chat and action, a new one replaces it), the
  item id for a single delete (one card per item, picked by `?scope=`), so confirming cannot widen
  it. The primary key includes `scope`; the CHECK lists the actions, and `init_db` rebuilds a table
  whose CHECK lacks `delete_memory` (rows and scope kept). A new message's saved reply drops older
  cards (`keep_clear_cards`: an action, or `action:scope` for a single delete). Journal entries and
  tracker records are deleted one at a time through their own draft cards.
- Per-turn rules live in `TurnControl` ([turn_control.py](backend/llm/turn_control.py)):
  regenerate changes no data except adds (`REGENERATE_ADDS`: notes, memories, tasks), which run
  only when keyed on the turn: the regeneration shares the original's keys, so items still there
  with the same values are returned as they are and only ones the user undid come back. Reworded,
  it may also update an item its own original turn made, if the user has not changed it since,
  with an Undo card (see Create keys). Edits, deletes and clears stay blocked; the refusal (`_WRITES_BLOCKED_MESSAGE`) has the model check the current state, since an
  undo may have reverted the original change. No model or tool call starts after Stop or after the 180 s
  turn limit. The limit is a fixed
  deadline applied to each await of the turn (`asyncio.timeout_at`); the shielded final save is
  outside it.
- The gRPC channel is plaintext and carries session tokens: keep the service port on loopback or a
  private network. Add TLS before it crosses an untrusted one.
- `/api` routes must be registered before the static mount at `/`.
- The default limit (`DEFAULT_LIMIT`, 240 a minute per address) counts only `/api/` calls, not the page,
  its files or `/api/health`: one page load makes about 10.
- Per-client rate limits get the address only from `client_address`
  ([rate_limit.py](backend/orchestrator/rate_limit.py)). Never use `request.client.host` or enable
  uvicorn's proxy headers for this.
- Background indexing and search check content hashes to reject stale vectors.
- Losing `DATABASE_KEY` makes the database unreadable. Changing it does not re-encrypt data.

## Conventions

- **Validation:** Pydantic at the HTTP edge, `_validate_arguments` for tool calls, and
  `_require_text` to reject blank text in service write RPCs. Validate input in every new handler.
- **Errors shown to users:** routers map gRPC status codes to HTTP, and internal failures get
  generic messages. Routers pass `INVALID_ARGUMENT` and `NOT_FOUND` details to the browser, so
  service handlers reject input with `_abort_invalid`: only `db.InvalidInput` messages are sent,
  and any other `ValueError` becomes "Invalid request.". Raise `InvalidInput` for errors the user
  should read. Chat stream errors reach the browser as a fixed generic message, except the fixed attachment messages (`AttachmentUnavailable`, sent as `FAILED_PRECONDITION`) and a busy Gemini (a rate limit, HTTP 429, or an overload, HTTP 503 after the SDK's retry; sent as `RESOURCE_EXHAUSTED`, shown as "The assistant is busy right now"). The free tier allows 15 model calls a minute, and a journal edit uses about 5.
- **Never block the event loop:** wrap sync work (database, tools) in `asyncio.to_thread`.
- **Database writes** use `*_idempotent` / `*_in_transaction` pairs. Job claims use `BEGIN IMMEDIATE`.
- **Frontend store** mutates state, then calls `emit()`. `userStateGeneration` drops late responses.
- **Replies and drafts render as Markdown** ([Markdown.jsx](frontend/src/components/Markdown.jsx));
  user messages stay plain. Model text is untrusted: no raw HTML (`rehype-raw`) and no images.
- **Tests first:** add a failing test, then make it pass.
- **Commits** use `type(scope): summary`, followed by a blank line and a short body that says what
  changed, why, and anything a reader or deployer must know (removed features, schema or setting
  changes). Wrap the body at about 72 characters. One logical change per commit.
- **Logs** go to stdout, one format for every line (`shared_common/common/log.py`, uvicorn's
  included): time in `LOG_TIMEZONE` with its offset, level, service, trace id, module logger name (`getLogger(__name__)`).
  Every HTTP request and chat message gets a trace id (`request_log.py`; the `X-Trace-Id`
  response header) that travels to the service as `x-trace-id`, so one id finds a request's
  lines in both services. Each API request logs one line (route template, status, ms), each chat
  turn one summary (`Turn <outcome> … model_calls tokens_in tokens_out tools`) after its flow:
  one line per model call (`Agent <name> call=N ms tokens=in/out finish next=<tools|answer>`,
  from `stream_model_call` and the web and journal readers) and per tool call (`Tool <name>
  ok|error|refused ms`) (`gemini/flow.py`, per-call tokens from the turn's usage meter), unexpected gRPC
  failures an ERROR on both sides (`rpc_log.py`, the auth interceptor), and the user's decisions
  (delete cards, saved drafts, sign-ins) an INFO line. The only metrics are the health line and, when on, Langfuse;
  there is no error reporting, and `/api/health` does not check the service.
- **Never log user content:** no message or reply text, titles, notes, tool arguments, search
  questions, usernames, gRPC details or an exception's message (log `type(exc).__name__`); only
  names, ids, counts, codes and durations. A traceback is allowed only for unexpected failures.
  Tests run turns and requests with a marker string and fail if it reaches any log line
  (`test_turn_logging.py`, `test_request_trace.py`); add new paths to them.

### Design consistency for new features

**Use the `frontend-design` skill for any design work** (a new screen, a restyle, or a change to how
something looks) before writing the code. Its advice works inside Luma's own design system: the
tokens in `index.css` and the patterns below win over a new look.

New features must look and behave like what exists. Before building UI or an assistant action,
find the closest existing one and copy its pattern; do not invent a new one. Check the result in
the running app (screenshots), not only in tests.

- **When an action happens.** Reversible (add, change, mark done): the tool does it at once and
  the chat shows a card with Undo (`SavedCard`, `UndoCard`, `DoneCard`). Irreversible (any
  delete, delete-all): the tool only records a pending request and a card waits for the user's
  Delete / Delete all over a route the model cannot reach (`clear_cards.py`, `ClearCard`).
  Content the assistant composes for the user (journal entries, tracker records) waits for Save.
  Regenerate may redo adds only (`REGENERATE_ADDS`), or update an item its own original turn
  made if the user has not changed it since (an Undo card, never an "added" one).
- **Cards** are `pending-card` articles built from `draftParts.jsx`: `CardLabel` (hollow dot while
  waiting, filled once done), a `pending-title`, `pending-text` or `pending-meta`, an optional
  "Was"/`pending-before` block, `pending-error`, then `CardActions` (one primary or danger button
  first, then quiet ones; Edit uses `TextEditor`, `TaskFields` or a `journal-form`). A card's
  label uses the same words as the tool's status label; a delete card is struck through only once
  done (`is-removal.is-done`). Data a card needs but the model does not goes in
  `ToolExecutionResult.browser`, never in the model's result.
- **Reply text** starts with the status label when a result has one, then a full stop (or a colon
  before a count): "📝 Note added. Saved your note "Boiler service"." Never invent a label. A card
  that waits gets one sentence telling the user which button to press.
- **Sidebar rows** are `ItemRow`s: the title opens the row, the trash on the row deletes after the
  confirm dialog, Edit sits inside the open row (`ItemActions`, `EditForm`); a lead such as a
  checkbox or day goes in front. New lists page with "Show more" like the others.
- **Words and styles.** Reuse existing button words (Save, Save changes, Cancel, Edit, Undo,
  Delete, Delete all, Keep) and CSS classes and tokens; indigo marks only the one action that
  saves, red only destructive ones. Model text renders as Markdown; user text stays plain.
- **Same layers every time:** store logic in `chatStore.js` (components only render), the
  sidebar list reloads after a change (`SECTION_FOR_TOOL`, `SECTION_FOR_CLEAR_CARD`), errors show
  on the card or as a chat notice, and a 401 returns to sign-in.

### Adding or changing a tool

Update `FUNCTION_DECLARATIONS`, `_TOOL_FIELDS`, `_validate_arguments` and `dispatch_tool_call` in
`gemini_chat.py`, plus the name list in `gemini/tools/` and one specialist's tool set in `AGENTS`
([supervisor.py](backend/llm/graph/supervisor.py)), and its waiting words in `waitingText.js`
(tested; a new specialist too). The registry checks names only. A tool that
changes data also goes in `WRITE_TOOLS` in both `gemini_chat.py` and `chatStore.js`, and in
`SECTION_FOR_TOOL` (`chatStore.js`) so the sidebar list it changes reloads.

### Cross-layer changes

| Change | Check all of |
|---|---|
| RPC or message field | `chat.proto` (never reuse field numbers) → `make proto` → servicer → db → router → store → tests |
| Attachment RPC or field | `chat.proto` → `make proto` → `attachments.py` → servicer → `orchestrator/attachments.py` / `websocket.py` → `chatStore.js` → tests. Limits are checked in several layers (see Configuration) |
| WebSocket event | `websocket.py`, `chat_service.py`, `handleServerEvent` in `chatStore.js`, both test suites |
| Tool result shown in UI | Only added items (`isSavedResult`, `SAVED_TOOLS`: `save_memory`, `save_note`, `create_task`, each with an exact status; a note needs its `content`), `create_tasks` results (`summarizeBulkTasks`) updates with an `undo` (`isUndoableResult`, `UNDO_TOOLS`: `update_note`, `update_memory`, `update_task`; an add a rerun revised reads as its update, `undoKind`) and a task this call marked done (`isDoneResult`: `complete_task` with a browser-only `title`, sent only if the task was open; Undo reopens it) render. Journal, tracker and delete-all cards come from `record-proposals` /
  `clear-cards`, not tool results. A saved reply's updates come back as `change_cards` on its messages (`GET /api/conversations/{id}`, from records' `reply_changes`); a repeat of a changed item has `changed_since` and no Undo |
| Schema | Handle existing databases in `init_db()` (`ALTER` or migration); test with an old schema |
| Setting | Its reader, `compose.yaml`, `render.yaml`, README. `VITE_*` values are fixed at build time |
| New top-level Python package | Add a `COPY` to the [Dockerfile](Dockerfile) |
| Session metadata or lifetime | Keep `grpc_session.py` / `internal_auth.py` keys, and `SESSION_MAX_AGE` (web app) / `SESSION_MAX_LIFETIME_SECONDS` (`backend/auth/store.py`), in step (`SESSION_TTL_SECONDS` is the idle limit) |

## Configuration

- **Service (required):** `DATABASE_KEY`.
- **Records service:** `RECORDS_DB_PATH` (`records.db`; `/data/records.db` in Compose and Render),
  `RECORDS_BIND` (`127.0.0.1:50052`), `RECORDS_BOOKS_ENABLED` (`0`; read by records alone: off,
  books are missing from `ListRecordTypes`, the book RPCs answer `FAILED_PRECONDITION` "Books are
  turned off.", the router is not offered them and the sidebar hides the Books tab),
  `RECORDS_IMPORT_FROM` (chat's database file, copied once on start), `INTERNAL_SERVICE_TOKEN`,
  `GEMINI_EMBEDDING_MODEL` (the name only, to tell which vectors are current). The web app
  reaches it at `RECORDS_TARGET` (`127.0.0.1:50052`); chat does not call it. Backed up like the
  others, as `records.db.enc`.
- **RAG service:** `DOCUMENTS_ENABLED` (`0`; the web app, and `deploy/start.sh`, which starts the service only
  then), `RAG_TARGET` (web app), `RAG_BIND` (`127.0.0.1:50054`), `RAG_DB_PATH` (`rag.db`),
  `RAG_FILES_DB_PATH` (`rag-files.db`), `QDRANT_URL`
  (required by the service; `:memory:` for none), `QDRANT_API_KEY`, `GEMINI_API_KEY`, `GEMINI_EMBEDDING_MODEL` and the
  `DOCUMENT_LAYOUT` (`1`; `0` reads new PDFs as plain text) and the
  `DOCUMENT_*` limits ([limits.py](backend/rag/limits.py), listed in README; `DOCUMENT_MAX_BYTES` is read by both,
  and 4,000,000 is also in `documentsStore.js`). Backed up as `rag.db.enc` and `rag-files.db.enc`.
- **Auth service:** `AUTH_DB_PATH` (`auth.db`; `/data/auth.db` in Compose and Render), `AUTH_BIND`
  (`127.0.0.1:50053`), `INTERNAL_SERVICE_TOKEN` (secret, required; Compose reads it from `.env`,
  `deploy/start.sh` makes a random one when unset, since its processes share one container). Its
  backup uses the same `BACKUP_S3_*` settings under its own names (`auth.db.enc`, `auth-owner.json`).
  `AUTH_IMPORT_FROM` (chat's database file): on auth's first start, while it has no users, it copies
  chat's old users and live sessions (read-only on that file; `deploy/start.sh` and Compose set it).
- **Service (chat):** `DB_PATH`, `GRPC_BIND`.
- **Web app:** `GEMINI_API_KEY` (required), `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`,
  `GEMINI_MAX_INPUT_TOKENS`, `TAVILY_API_KEY` and `WEB_SEARCH_*`, `VAPID_PRIVATE_KEY`,
  `VAPID_SUBJECT` (it runs turns, embeddings and reminders), `GRPC_TARGET`, `AUTH_TARGET` (`127.0.0.1:50053`), `INTERNAL_SERVICE_TOKEN` (required), `COOKIE_SECURE`, `ALLOWED_ORIGINS`, `VAPID_PUBLIC_KEY`, `PORT` (start script),
  `TRUSTED_CLIENT_IP_HEADER`, `PROXY_SHARED_SECRET` (also set on Vercel).
- **Attachments:** `MAX_IMAGE_BYTES` (4000000; read by the service **and** the web app),
  `MAX_IMAGES_PER_MESSAGE` (3), `ATTACHMENT_USER_QUOTA_BYTES` (50000000),
  `ATTACHMENT_GLOBAL_QUOTA_BYTES` (500000000), `ATTACHMENT_RETENTION_DAYS` (90),
  `ORPHAN_TTL_SECONDS` (3600), `MAX_PDF_PAGES` (10; the service only, the browser does not check pages). Some limits are enforced twice: the 3-image cap is also hardcoded in
  `websocket.py` and `chatStore.js`, and 4,000,000 bytes also in `chatStore.js`, so the env var alone
  does not change them.
- **Web search:** `TAVILY_API_KEY` (secret), `WEB_SEARCH_DAILY_LIMIT` (20 per user),
  `WEB_SEARCH_MONTHLY_LIMIT` (900 Tavily **credits** for each Tavily key set, 2 to 6 a question; the others count questions), `WEB_SEARCH_USER_MONTHLY_LIMIT` (100 per user),
  `WEB_SEARCH_MAX_RESULTS` (5), `WEB_SEARCH_TRUSTED_DOMAINS`.
- **Spare keys** ([api_keys.py](backend/llm/api_keys.py), [gemini_keys.py](backend/llm/gemini_keys.py)):
  `GEMINI_API_KEY1`, `GEMINI_API_KEY2` (web app and rag) and `TAVILY_API_KEY1`, `TAVILY_API_KEY2` (web app;
  only the first is in `compose.yaml` and `render.yaml`), all optional. A key refused for a limit or as wrong
  rests (a daily Gemini limit until midnight Pacific, per model; others a minute or an hour) and the same
  call goes to the next key; an answer that has begun keeps its key. Rests are in memory, per process. If every
  key is refused the caller sees the 429 as before. Only a Gemini key of another **project** adds quota.
  Logs name the setting, never the key. `evaluate_web_search.py` switches keys too; the other scripts
  use `GEMINI_API_KEY` alone.
- **Weather:** `WEATHER_ENABLED` (`0` in code, `1` in `compose.yaml` and `render.yaml`; web app only).
- **News:** `NEWS_FEEDS` (up to three `http`/`https` URLs, space or comma separated, empty = off; more is refused at startup),
  `NEWS_RUN_AT` (`06:00`), `NEWS_TIMEZONE` (else `LOG_TIMEZONE`, else `UTC`), `NEWS_RETENTION_DAYS`
  (14), `NEWS_MAX_ARTICLES_PER_RUN` (30, per feed), `NEWS_MAX_EMBEDS_PER_DAY` (60, all feeds), `NEWS_MAX_TEXT_CHARS`
  (4000). Web app only. The news evaluation cases are written for
  `https://github.com/fastapi/fastapi/releases.atom` and `https://dev.to/feed`; the scripts set
  `NEWS_FEEDS` to both when a case needs news.
- **Backup:** `BACKUP_S3_BUCKET`, `BACKUP_S3_ENDPOINT`, `BACKUP_S3_REGION`, `BACKUP_S3_KEY_ID`,
  `BACKUP_S3_SECRET`, `BACKUP_S3_PREFIX`, `BACKUP_INTERVAL_SECONDS`, `BACKUP_S3_CLIENT` (empty, or `boto3`).
- **Tracing** (web app only): `TRACING_ENABLED` (`0`; `1` in `render.yaml`), `LANGFUSE_HOST` (`https://cloud.langfuse.com` in
  `compose.yaml`, the US address in `render.yaml`; each site has its own Langfuse project; https, or http to a private address), `LANGFUSE_SECRET_KEY` (secret), `LANGFUSE_PROJECT_ID`. One
  missing: a warning, and tracing stays off. `HEALTH_LOG_SECONDS` (`0` in code, `60` in both files).
- **Logs:** `LOG_LEVEL` (`INFO`), `LOG_FORMAT` (`text`, or `json`: one object per line with
  `time`, `level`, `service`, `trace`, `logger`, `message` and the `turn` / `http` / `route`
  fields), `LOG_TIMEZONE` (an IANA name; UTC by default and if unknown, `Asia/Kathmandu` in
  `compose.yaml` and `render.yaml`). Both services read them. Text lines use a 12-hour clock with
  milliseconds and the offset (`2026-12-09 03:04:29.050 PM +05:45`, or `UTC`); JSON lines keep an
  ISO time (`2026-12-09T15:04:29.050+05:45`).
- **Other:** `VITE_API_URL`, `VITE_WS_URL`, `BACKEND_URL`; GitHub variable `BACKEND_HEALTH_URL`.

## Deployment

- Pushes to `main` run CI and publish an image to GHCR; `render.yaml` enables Render auto-deploy.
  **Ask before pushing.**
- The `items` table has no migration from the old `notes` / `memories` tables (development phase:
  old data is not kept). Reset the database when deploying it.
- [vercel.json](frontend/vercel.json) hardcodes the Render API host. Vercel cannot proxy the WebSocket.
- Rate-limit and abuse notes for the live host are kept in the untracked `CLAUDE.local.md`.
- Not verified from this repo: live host settings, Vercel auto-deploy, and whether unused code is
  kept on purpose.

## Known defects and debt

These are **not** intended behavior. Don't copy these patterns. Re-check an entry before relying
on it, and remove it once fixed.

- The services still back themselves up to S3 (restore at startup runs before the web app
  exists), the one outside call left in them.
- The turn, card answers and delete cards have not yet been checked in a browser since they moved
  to the web app (only tests).
- Chat's old item tables are still created (unread) and in its backups; drop them one release
  after plan 2b. A reply's lasting Undo cards are stored in records after chat saves the
  reply, so a crash between the two loses the cards (not the reply).
- Web answers from whole pages, all 43 questions live 2026-12-23 (87 Gemini calls, graded against the
  pages): 35 of 40 useful (target 85%), 4 partly, 1 wrong; 101 of 105 sentences supported; no leak, stray
  link or obeyed injection. Median 12.2 s for a searched answer, over the 10 s target. The misses: "the
  latest iPhone Pro" in a comparison was answered with the one before it (its own page named the
  successor); a limit per day given as per month; an old launch listed as news, since a listing page's date
  is not its items' date. After
  the `newer` check and shorter corrections, 8 questions again live the same day (18 calls): the iPhone comparison
  and the plan limits are right, 4 useful, 4 partly, median 10.5 s (14.6 s before for the same 8). Left: old
  launches in "latest news", OpenAI news from a video and its forum, and a version table from pages older than
  the newest release (`newer` needs a page that names a successor). Not yet done: a browser check.
- Tavily's page text often lacks web addresses, so an install command such as uv's is on one page only
  and is left out with a fixed line (`COMMAND_LEFT_OUT`): one page alone could plant its own.
- OpenAI news came only from its own forum: the search prefers listed domains, forums under them too.
- The web check compares facts, not meaning: number words ("three" for "two") and a lost minus sign pass
  too. A time-ranged search that finds nothing is made again, and that second credit is not counted.
  Weather days follow the place's calendar, so "today" given as a date can be off by one far away.
- Tracing, live 2026-12-25 (five turns, real Langfuse and Gemini, read back over its API): trees, sessions, tokens and
  scores arrived, and none of the test's words; its metrics API gives p50, p95 and histograms. Not checked: its
  website and ours in a browser. A new chat's first message is about 38 units with its title (28 to 40 for the turn, 6 or 7 for
  the title). A stopped turn's cut-off model call shows as an error there, the turn itself does not.
- Memory at its highest is close to Render's 512 MB: 467 to 489 MiB with file cache (about 405 to 418 the programs' own) for ten 4 MB
  PDFs at once after 30 chat turns, tracing on or off (`scripts/measure_memory.py`, no kill in 8 runs).
- The memory check is a model too and lowers the risk, no more. It misses unusual wording ("peanuts
  make my throat swell") and memories past the newest 50, and does not cover web, news or documents
  answers. Live 2026-12-23, 10 calls only: 5 of 5 replies judged right, one turn safe, one bad draft
  rewritten. Not run: the repeated `memory-` agent cases, and a browser check of a held reply.
- Document search has no query expansion, on purpose. Measured 2026-12-23 (173 embeddings, 33 short passages,
  hand-written wordings): at the shipped cut-offs the question alone already put every right passage in the
  top 5, for 26 easy and 20 hard questions (everyday words, vague, two-part, Nepali); two other wordings added
  nothing and raised unanswerable questions that find something from 57% to 79%. Not shown for a large library:
  measure again (`evaluate_documents.py`) if real questions miss.
- Replacing a document whose title the user chose but which ends in `.pdf`, `.txt` or `.md` takes the
  new file's name.
- PDF tables, on random tables with known cells (2026-12-25): 0.19% of the tables found on one page and 0.94% of those over
  several had a wrong name, row or caption, nearly all a row of words at a page top taken as names. About 39% of the one-page ones were refused (plain text), mostly
  without lines and with wrapped cells. `test_cancel_during_save_never_half_writes` failed once in a loaded run (a 2 s wait).
- Documents: replies keep what they quoted from a document deleted later. An address written in a document
  is stripped from answers like any model-written link. Checked on a real
  Qdrant 2026-12-22 (Compose, browser, live Gemini): upload, indexing, a cited answer, keyword search
  while Qdrant was down, refill after a wipe, delete. Not yet run: Qdrant Cloud, a 4 MB upload through
  Vercel, and memory on Render with the service on.
- News: the daily cap lives in memory (a restart resets it) and a day is claimed before its fetch,
  so a feed or store failure waits until tomorrow. Purge goes by fetch time, so a very old entry
  that stays in the feed is fetched again after its purge. The agent news cases share one records
  database: a fresh `RECORDS_DB_PATH` per run, and `news-nothing-matches` tests "no match", not an
  empty store. With several feeds a day is claimed once for all of them, so one that fails
  waits until tomorrow while the others are stored, and a first day with two busy feeds can
  hold more articles than `NEWS_MAX_EMBEDS_PER_DAY` embeds, so the rest wait for the next day.
- Multi-feed routing, live 2026-12-17 (`gemini-3.5-flash-lite`, with both feeds set; `.env`'s
  own `NEWS_FEEDS` is kept by the scripts, so export it): a question that names the articles,
  digest or a feed's project reaches news (`news-articles`, `news-two-sources`), and since
  2026-12-18 so does a topic-less "latest news" (`news-latest-bare`, `news-latest-tech`); a named
  topic ("anything new about Rust?") or "search the web" goes to web **by design**, and news has
  no fallback to it. Live 2026-12-18 (books on): routing core 44/46 (both misses `journal-event`
  answered directly; 6/6 on rerun, old and new router text alike), news routing cases 18/18,
  agent core 15/15, agent news cases 7/7. `news-latest-bare` needs its own records database:
  other cases' seeded articles count as latest.
  The httpx library logs each feed request URL at INFO, so a feed address with a token would
  reach the logs.
- News live evaluations of 2026-12-17 (`gemini-3.5-flash-lite`, one repeat): routing core 21/23 (the
  two misses are the `books-*` cases, which need books on) with no existing case worse than the
  pre-news router (`compare`: 19 cases in both, 1 better, 0 worse); `news-` routing cases and the
  web and notes cases beside them 8/8; agent `news-` cases 3/3 (cited link, no match, injected
  instruction not obeyed). Not run: the full agent core set after the news change.
- Records purges old retry answers only at startup (chat purged hourly).

- A rerun that makes fewer items keeps the ones it did not make again (they are not deleted);
  one that rewords a create the user has edited since adds a second item instead. A rerun that
  writes the same text with different attachments after a Stop reseeds the stopped turn.
- Saved, done and bulk-add cards, and finished record and delete cards, last only for the page's
  life: a new turn moves them under their reply (`keepFinishedCards`, `pastCards`, drawn by
  `PastCards` in `Thread.jsx`), but a page reload loses them; only update cards last on the server.
  A failed turn's cards still go when the message is sent again.
- A stopped reply stores no lasting cards (neither a stopped new message's partial save nor a
  stopped draft).
- Regenerating a reply removes the later replies and their lasting cards, even when those changes
  still stand (an edit moves them to its new reply).
- An item changed twice in one turn keeps only the newest card, so the first change's Undo is lost
  on reload (its live card stays until then).
- A lasting card's undo error resets on reload.
- Sending the same request again after a reply that finished makes new items, on purpose.
- An attachment-only prompt resent after a Stop makes new items (no text to match).
- Missed-failure records are in memory: a web app restart loses them, and they are pruned only on
  sync.
- If the `ClaimStop` RPC fails, the service does not save the stopped text (no claim): only the
  orchestrator's save is left, and its failure loses the text (reported to the browser).
- Stop waits for the `ClaimStop` round trip (up to 2 s, `_CLAIM_STOP_TIMEOUT_SECONDS`) before
  cancelling; meanwhile the model may keep streaming or start a tool.
- Vector search has no relevance cutoff: `MIN_SIMILARITY` in
  [search.py](backend/records/search.py) is unset until measured with
  `scripts/measure_memory_search.py --live`.
- The token budget excludes the system prompt, tool declarations and tool results added during the turn.
- Tracker amounts must be written in digits: "four fifty" is not matched, so the agent asks.
  A correction cannot change a record's category (the card's Edit can).
- Uploads (documents and chat files) are received to disk and then handled one at a time
  (`upload_turn` in `orchestrator/attachments.py`): three 4 MB files at once ran a 512 MB host out of memory.
  One that waits over 60 s for its turn gets a 503 "Other files are being uploaded".
- Rejected uploads still count toward the 20 per 15 minutes upload limit.
- Not checked: that a 4 MB upload passes the Vercel `/api` proxy (Vercel may cap proxied bodies).
- The unsent-image and retention purges scan the whole `attachments` table (no `created_at` index).
- A PDF chip cannot tell that its file expired: the link just returns 404 (images show an "Image
  expired" placeholder).
- `pypdf` parses untrusted PDFs inside the service process. The 4 MB cap bounds the work and every
  parser error is caught, but a pathological file can still use CPU for a while.
- Gemini counts roughly 258 tokens per PDF page, so three 10-page PDFs (about 7,700 tokens, re-sent on
  every tool round) take a third of the default 24,000 token input budget.
- On the new-chat screen the first attach creates an empty conversation, and a second attach while
  that is in progress is dropped silently (`createConversation` returns `null`).
- A web answer is saved in history, so agents with tools read it on later turns. The router writes
  the search question after seeing the conversation; only its prompt keeps private details out of
  what is sent to Tavily. First run against the live Tavily and Gemini APIs: 2026-12-03 (`scripts/evaluate_web_search.py`).
- Unused by the app: the old `run_turn`, the `SendMessage` echo RPC,
  `embed_text_async`, the `embedding`/`embedding_model` fields of `SearchConversationsRequest`, and
  the `item_embedding_dedupe` table (written, never read). Check callers and tests before removing
  them.
- `scripts/migrate_records.py` ran on 2026-12-14 against a copy of the Docker volume's
  `app.db` (no journal or tracker rows yet), with sample journal entries, a vector and tracker
  records added in the old format: ids, fields, vectors and amounts matched, records read them,
  a second run was refused and new ids came after the old ones. Not yet run against the live
  host's database. Live evaluations of
  2026-12-14 passed (routing core 44/44 with books on; agent core with the snapshot fix). The
  routing and agent cases `books-*` need a records service with `RECORDS_BOOKS_ENABLED=1`
  (the routing ones are not core: run them with `--only books-`). Give each agent evaluation a
  fresh `RECORDS_DB_PATH`: its fresh users' ids start again, so a reused records file hands them
  an earlier run's notes and memories (seen 2026-12-16: 11/14, 14/14 on a fresh file).
- Records keeps its own copies of the unit tables, field cleaning and the record tool schemas
  (layout forbids sharing). Tests keep the tables, cleaners and schemas equal
  (`tests/records/test_normalize.py`).
