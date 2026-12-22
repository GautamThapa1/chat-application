# Luma: full architecture

State of the code on 2026-12-22. The big picture is
[architecture-full.svg](architecture-full.svg) (sharp at any zoom) or
[architecture-full.png](architecture-full.png). When this file and the source disagree, the
source wins.

## In numbers

| What | Count |
|---|---|
| Processes | 5: web app, auth, chat, records, rag. Locally also Qdrant |
| Agents | 1 router and 13 hand-offs: 8 specialists with tools, 5 single-purpose parts without |
| Tools | 37: 12 only read, 8 act at once with Undo, 17 only make a card |
| HTTP routes | 57, plus the WebSocket `/ws` |
| gRPC methods | 119: auth 9, chat 39, records 61, rag 10 |
| Databases | 4 encrypted SQLite (SQLCipher) files, one for each service |
| Background workers | 4: embeddings, reminders and news in the web app, indexing in rag |

## The parts

```mermaid
flowchart TD
    B["Browser: React"] -->|/api| V["Vercel"] --> W
    B <-->|WebSocket| W
    subgraph W["Web app: FastAPI, one process"]
        H["HTTP routes"]
        S["WebSocket, GenerationHub"] --> T["TurnRunner"] --> A["Agent library: backend/llm"]
        K["Workers: embeddings, reminders, news"]
    end
    W -->|gRPC| AU["auth :50053"] --- DA[("auth.db")]
    W -->|gRPC| CH["chat :50051"] --- DC[("app.db")]
    W -->|gRPC| RE["records :50052"] --- DR[("records.db")]
    W -->|gRPC| RA["rag :50054"] --- DG[("rag.db, rag-files.db")]
    RA -.->|locally| Q[("Qdrant")]
    W --> O["Gemini, Tavily, Web Push, news feeds"]
    RA -->|embeddings| O
```

| Part | Folder | Job | Tables it owns |
|---|---|---|---|
| Web app | `backend/orchestrator` | Routes, socket, turns, card answers, three workers | none |
| Agent | `backend/llm` | The LangGraph agent. A library that runs inside the web app | none |
| Auth | `backend/auth` | Accounts, passwords, sessions | `users`, `sessions` |
| Chat | `backend/chat` | Conversations, attachments, stopped drafts, agent state, delete cards, usage counts | `conversations`, `messages`, `attachments`, `stopped_drafts`, `agent_checkpoints`, `agent_checkpoint_writes`, `turn_markers`, `turn_seeds`, `conversation_response_requests`, `pending_confirmations`, `api_idempotency`, `journal_questions`, `web_searches`, `turn_usage`, `blocked_users`, `users` (ids only) |
| Records | `backend/records` | Everything the user saves, the rules for dates and units, shared news | `items` (notes and memories), `item_vectors`, `item_embedding_jobs`, `tasks`, `task_reminders`, `push_subscriptions`, `journal_entries`, `journal_vectors`, `tracker_records`, `tracker_amounts`, `books`, `news_articles`, `news_vectors`, `news_runs`, `reply_changes`, `api_idempotency`, `idempotency_keys`, `migrations` |
| RAG | `backend/rag` | Uploaded documents: text, passages, vectors, search | `documents`, `document_chunks`, `embed_usage` |

`app.db` also still holds unused item tables from before records existed.

## The agent

```mermaid
flowchart LR
    R["Router"] -->|answers itself| E["Reply"]
    R -->|up to 3 parts| H["Hand-off"]
    H --> S["8 specialists: Gemini and tools in a loop"]
    H --> P["5 single-purpose parts: no tools"]
    S --> N{"More parts?"}
    P --> N
    N -->|yes| H
    N -->|no| K["Park"]
    K -->|no drafts| E
    K -->|drafts| C["Wait for Save or Dismiss"]
```

- A specialist gets at most 5 tool rounds in a reply and 8 calls in a round, run one after another.
- Each part starts from the conversation and the router's instruction, never from another part's
  tool calls. The router never gets control back.
- News, documents, journal, trackers and books text is held until code has checked it.

### Specialists and their tools

**R** only reads. **U** acts at once and shows an Undo card. **C** only makes a card: nothing
changes until the user presses its button.

| Specialist | R | U | C |
|---|---|---|---|
| Notes (5) | `list_notes` | `save_note`, `update_note` | `delete_note`, `clear_notes` |
| Tasks (7) | `list_tasks` | `create_task`, `create_tasks`, `update_task`, `complete_task` | `delete_task`, `clear_tasks` |
| Search (7): notes and memories | `search_notes`, `search_memories`, `list_memories` | `save_memory`, `update_memory` | `delete_memory`, `clear_memories` |
| Journal (5) | `list_journal_entries` | | `propose_journal_entry`, `update_journal_entry`, `delete_journal_entry`, `clear_journal` |
| Trackers (5) | `list_tracker_records` | | `propose_tracker_record`, `correct_tracker_record`, `delete_tracker_record`, `clear_tracker_records` |
| Books (4) * | `list_books` | | `propose_book_record`, `update_book`, `delete_book` |
| News (1) * | `search_news` | | |
| Documents (3) * | `list_documents`, `search_documents`, `read_document` | | |

### Single-purpose parts

| Part | Gemini calls | How it works |
|---|---|---|
| Web search | 1 | Code calls Tavily. The model names passages, and code checks them and writes the citations |
| Journal question | 1 | Code picks the entries. The model answers from them only |
| Tracker totals | 0 | records adds up the amounts for each unit |
| Finished books * | 0 | Code lists the books of a period |
| Task list | 0 | Shows a live card of the tasks |

\* Offered only when switched on: books by `RECORDS_BOOKS_ENABLED`, news by `NEWS_FEEDS`, documents
by `DOCUMENTS_ENABLED` and only to a user who has uploaded one. The router reads the titles of
the newest 30, not what is in them.

## One chat message

```mermaid
sequenceDiagram
    participant B as Browser
    participant W as Web app
    participant C as Chat
    participant R as Records or rag
    participant G as Gemini
    B->>W: message
    W->>C: GetTurnContext, then ReserveTurn
    W->>G: router
    G-->>W: answer or hand-offs
    loop each part
        W->>G: specialist
        G-->>W: tool calls
        W->>R: read or write
    end
    W-->>B: text and cards as they come
    W->>C: SaveTurn (message and reply together)
    W-->>B: complete
    W->>R: StoreReplyChanges (Undo cards)
    W->>C: RecordTurnUsage
```

A failed turn saves no message, but changes that tools already made stay.

## Uploaded documents

1. rag checks the file, takes out its text, cuts it into passages and drops the file.
2. Its worker embeds up to 15 passages every 20 seconds, at most 300 a day for a user and 700 in all.
3. A question reaches the documents specialist if the router sees it is about the user's files, from its
   wording or because it names one of their titles.
4. Search joins meaning and words. Locally Qdrant compares the vectors; live, with
   `QDRANT_URL=:memory:`, rag compares the ones in `rag.db`.
5. The answer cites passages, and code turns each citation into a link that opens the passage. If
   nothing matches, code writes "I couldn't find that in your documents."

## Background workers

| Worker | Runs in | Looks every | Does |
|---|---|---|---|
| Embeddings | web app | 5 s | Vectors for notes, memories and journal entries |
| Reminders | web app | 5 s | Sends due task reminders by Web Push |
| News | web app | 60 s, once a day | Reads the feeds, stores, removes old articles, embeds |
| Indexing | rag | 2 s | Embeds document passages |

## Where it runs

| | Local: Docker Compose | Live: Render free plan |
|---|---|---|
| Shape | Six containers, the first five from one image | One container, 512 MB, every process inside |
| Frontend | Served by the web app | Vercel, with the socket going straight to Render |
| Uploaded PDFs | `rag-files.db` | `rag-files.db` |
| Vectors of documents | Qdrant | `rag.db` |
| Disk | Volumes | Wiped on restart; each database is restored from S3 |

## Rules the code keeps

- One web app process only: running replies, sockets and rate limits are in memory.
- No service calls another, and each alone touches its own database.
- Only the web app calls outside services. Exceptions: rag (Gemini embeddings, Qdrant) and each
  service's own S3 backup.
- User data is always filtered by the signed-in user, never by an id the model gives.
- The model cannot confirm a card, and can change an item only by an id it was just shown.
- Logs never hold what users write.
