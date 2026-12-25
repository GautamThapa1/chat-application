# Luma — AI Chat Assistant

A modern AI-powered chat application built with **Python, FastAPI, and Google Gemini**. Luma combines real-time AI conversations with persistent chat history, note management, and task management.

[GitHub repository](https://github.com/GautamThapa1/chat-application)

## ✨ Features

- **AI Conversations** — Stream real-time responses using Google Gemini.
- **User Authentication** — Secure registration, login, and session management.
- **Chat History** — Create, manage, delete, and search conversations by title as you type.
- **Notes Management** — Save, search, and retrieve personal notes.
- **Long-Term Memory** — Save user context when you ask Luma to remember it (separately from notes), retrieve it when relevant, and undo a newly saved memory.
- **Attachments** — Attach PNG or JPEG images, or short PDFs, to a message and ask Gemini about them (see [Attachments](#-attachments)).
- **Task Management** — Create, list, reschedule, complete, and delete tasks; clearing all tasks requires explicit confirmation.
- **Add Many Tasks at Once** — List several tasks in one message (up to 50) and get one summary of what was added and what was not.
- **Journal** — Mention something that happened and confirm the draft to log it; find entries by date or topic and ask questions answered only from them, with sources (English).
- **Trackers** — Log amounts like "Spent 450 on lunch" or "Ran 5 km in 28 min", confirm each record on its card, fix one with "sorry, it was 350", and ask totals such as "how much did I spend on food this week?", added up from saved records, never by the AI.
- **Books Read** (off by default; `RECORDS_BOOKS_ENABLED=1`) — Say "I finished Dune by Frank Herbert yesterday", press Save on the card, and later ask "which books did I finish this month?" for an exact list. A Books tab appears in the sidebar while it is on.
- **News** (off by default; `NEWS_FEEDS`) — Daily-fetched feeds (up to three) are stored and searched by meaning, and questions about them are answered with links the server writes (see [News](#-news)).
- **Documents** (off by default; `DOCUMENTS_ENABLED=1`) — Upload PDF, text and Markdown files and ask about them. Answers cite the passages they rest on, and a click opens the passage (see [Documents](#-documents)).
- **Usage page** (off by default; `ADMIN_USER_IDS`) — The listed accounts see every user with their join date, last activity, messages, model calls, tokens and web searches, and, while documents are on, stored documents and document embedding calls. Counts only, never content, with Block and Unblock for each account. Find your id at `/api/me` while signed in.
- **Daily limit** (`DAILY_MESSAGE_LIMIT`, 30; `0` is off) — messages each user may send a day; admins are not limited. It resets at midnight Pacific.
- **Weather** (`WEATHER_ENABLED`; on in `compose.yaml` and `render.yaml`) — "Will it rain in Pokhara tomorrow?" is answered from [Open-Meteo](https://open-meteo.com) in words the server writes, up to 15 days ahead. No key is needed, but its free service is for non-commercial use only: set `WEATHER_ENABLED=0` otherwise, and such questions go to web search. Only the place name and its coordinates are sent.
- **Tracing** (`TRACING_ENABLED`; off by default) — Shows each chat turn in [Langfuse](https://langfuse.com) as a timeline: agents, model calls with their tokens, tools, and the steps inside each service, with scores from checks the app already makes. Names, times and counts only, never what anyone wrote. To turn it on, create a Langfuse project, set `LANGFUSE_SECRET_KEY` and `LANGFUSE_PROJECT_ID`, then `TRACING_ENABLED=1`.
- **Task Reminders** — Optional Web Push reminders 15 minutes before task deadlines, including when the app is closed.
- **Gemini Function Calling** — Execute note, memory, and task actions; clearing notes or tasks requires explicit confirmation.
- **gRPC Communication** — Separate application logic from the backend service.
- **SQLite Storage** — Persistent data storage, one encrypted file per service: auth (users and sessions), chat (conversations, attachments, the agent's saved state) records (notes, memories, tasks, journal entries, tracker records and books) and rag (uploaded documents). The services never call each other; the web app calls each.

## 🛠 Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12+ | Backend |
| FastAPI | API and WebSocket server |
| Google Gemini | Streaming chat and native function calling |
| gRPC | Inter-service communication |
| SQLite | Database |
| HTML, CSS, JavaScript | Frontend |
| uv | Dependency management |

## 📁 Project Structure

```text
backend/
├── orchestrator/    # AI orchestration and WebSockets
├── service/         # gRPC service and database
├── proto/           # Protocol Buffer definitions
└── generated/       # Generated gRPC code

frontend/            # Web interface (React + Vite)
tests/               # Automated tests

Makefile
pyproject.toml
uv.lock
```

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/GautamThapa1/chat-application.git
cd chat-application
```

**2. Install dependencies**

```bash
uv sync
```

**3. Configure environment variables**

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
# Optional spare keys, used when the one before reaches its limit:
# GEMINI_API_KEY1=
# GEMINI_API_KEY2=
# TAVILY_API_KEY1=
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_MAX_INPUT_TOKENS=24000
DATABASE_KEY=your_long_random_database_key
# Services trust only this shared token (Docker Compose needs it; the Render
# start script makes a random one when unset). Any long random string.
INTERNAL_SERVICE_TOKEN=your_long_random_internal_token
VAPID_PRIVATE_KEY="your VAPID private key in PEM format"
VAPID_PUBLIC_KEY=your VAPID application server public key
VAPID_SUBJECT=mailto:you@example.com
# Optional logging: LOG_LEVEL (default INFO), LOG_FORMAT text (default) or json
LOG_LEVEL=INFO
LOG_FORMAT=text
# Documents: 1 lets users upload PDF, text and Markdown files (needs `make rag`
# when run without Compose). Off by default.
DOCUMENTS_ENABLED=0
# Zone for log times (IANA name; default UTC). Compose and Render use Nepal time.
LOG_TIMEZONE=Asia/Kathmandu
```

The web app (`app` in Compose) is the only process that calls Gemini, Tavily and
Web Push, so it reads `GEMINI_*`, `TAVILY_API_KEY`, `WEB_SEARCH_*` and the VAPID
keys. The auth, chat and records services sit on an internal network with no
outside access; records reads only `GEMINI_EMBEDDING_MODEL`, the model's name.

Web Push requires HTTPS (localhost is allowed for development). Generate a
VAPID key pair with `uv run vapid --gen`, then set the private PEM as
`VAPID_PRIVATE_KEY` and the browser application-server key from
`uv run vapid --applicationServerKey --private-key <private-key-file>` as
`VAPID_PUBLIC_KEY`. Keep the private key secret and out of version control.
After signing in, use **Enable task reminders** and allow browser notifications.
The browser's timezone is saved with the account; date-only task deadlines use
9:00 AM in that timezone. A reminder is scheduled for 15 minutes before the
deadline, and its push-service TTL is limited to the remaining time before that
deadline.

Notes and memories are indexed with Gemini embeddings. The records service
queues new and updated items (the web app embeds them), backfills missing ones at startup, and retries failed
embeddings without delaying or undoing saves. Text, vectors and indexing jobs
all live in records' encrypted SQLite database; search compares the query with each
of the user's own vectors, combines that with keyword matching, and falls back
to keyword-only search if query embedding fails.
`/api/conversations/search` matches conversation titles only (case-insensitive,
at least 4 characters), newest first. The `/api/memories` list, search, create,
update, and delete endpoints provide a separate management API for a future
Settings page.

Chat history is trimmed to the newest complete turns that fit this input-token
budget. The current message is included in the count; messages exceeding the
budget are rejected. The default budget is `24000`.

`DATABASE_KEY` encrypts the SQLite database with SQLCipher. Keep it secret and
back it up securely: the database cannot be opened if the key is lost. On first
startup, an existing plaintext `app.db` is migrated to an encrypted database.

**4. Start the gRPC services**

The chat service first, then the auth service (users, passwords and sessions,
in its own `auth.db`) and the records service (notes, memories, tasks, journal,
trackers and books, in its own `records.db`), each in its own terminal:

```bash
make service
make auth
make records
```

On its first start the auth service copies the users of an existing `app.db`
(`AUTH_IMPORT_FROM=app.db make auth`); after that it keeps them itself.

**5. Start the application**

In a separate terminal:

```bash
make back
```

**6. Open the application**

Visit [http://localhost:8000](http://localhost:8000).

## 🐳 Docker

Run the whole stack (gRPC service and web app) with one command:

```bash
cp .env.example .env        # then set GEMINI_API_KEY and DATABASE_KEY
docker compose up --build
```

Gemini configuration is provided to the gRPC service; the web app calls it
over gRPC and does not receive the Gemini API key.

Open [http://localhost:8000](http://localhost:8000).

- The SQLite database, vectors included, lives in the `app_data` volume, so
  data survives `docker compose down`. Only
  `docker compose down -v` deletes it.
- Only port `8000` (web) is published. The gRPC port stays on the private
  compose network.
- Keep **one** app worker. Running replies are tracked in the app process's
  memory, so do not scale `app` or add uvicorn workers.
- Back up `DATABASE_KEY`: the encrypted database cannot be opened without it.

| Variable | Used by | Purpose |
|---|---|---|
| `GRPC_TARGET` | app | Address of the gRPC service (Compose sets `service:50051`; local default is `127.0.0.1:50051`) |
| `GRPC_BIND` | service | Interface the gRPC server listens on (default `127.0.0.1`) |
| `DB_PATH` | service | Database file path (default `app.db`) |
| `TRUSTED_CLIENT_IP_HEADER` | app | Header your host's edge sets to the client address, used by rate limits (`cf-connecting-ip` on Render; unset locally) |
| `PROXY_SHARED_SECRET` | app, Vercel | 32+ random characters; lets rate limits count visitors who arrive through the Vercel proxy |
| `HEALTH_LOG_SECONDS` | app | Seconds between `Health …` log lines: each program's memory, turns running, uploads and document passages waiting (default `0`, off; `60` in Compose and Render; at least 10) |
| `TRACING_ENABLED` | app | `1` sends each chat turn's steps, timings, token counts and checks to [Langfuse](https://langfuse.com) (default `0`). Never text, titles, names or ids: a conversation is sent as a keyed hash. Needs the three settings below |
| `LANGFUSE_HOST` | app | `https://cloud.langfuse.com` in Compose and Render, none otherwise. Must be `https://`, except on this computer or a private address |
| `LANGFUSE_SECRET_KEY`, `LANGFUSE_PROJECT_ID` | app | From the Langfuse project's settings; the key is secret. Without all three, tracing stays off with a warning |
| `RECORDS_TARGET` | app | Address of the records service (Compose sets `records:50052`; local default `127.0.0.1:50052`) |
| `RECORDS_DB_PATH` | records | Records database file (default `records.db`; `/data/records.db` in Compose and Render) |
| `RECORDS_BOOKS_ENABLED` | records | `1` turns on books read (default `0`); only records reads it |
| `RECORDS_IMPORT_FROM` | records | Chat's database file: on start, copies its notes, memories, tasks, journal entries and tracker records once (each batch once; or run `scripts/migrate_records.py` for the journal and trackers) |

## 🔎 Web search

Luma can answer from the web with inline citations, using
[Tavily](https://tavily.com).

Web pages are untrusted: the Gemini calls that read them have no tools, chat history
or memories, and the server adds the links itself, only to URLs Tavily returned. A page can still make an answer wrong, so check the sources.
The search queries, written by the model, are sent to Tavily.

| Variable | Default | Purpose |
|---|---|---|
| `TAVILY_API_KEY` | none | Secret. Without it, web questions answer "Web search is unavailable right now." |
| `WEB_SEARCH_DAILY_LIMIT` | `20` | Web questions per user per UTC day |
| `TAVILY_API_KEY1`, `TAVILY_API_KEY2` | none | Secret, optional. Used when the key before is refused (rate limit, or its credits are used up) |
| `WEB_SEARCH_MONTHLY_LIMIT` | `900` | Tavily credits for all users per UTC month and per key: two keys double it (the free plan has 1,000 each). A web question uses 2 to 6: one per search, one for reading the pages |
| `WEB_SEARCH_USER_MONTHLY_LIMIT` | `100` | Web questions per user per UTC month |
| `WEB_SEARCH_MAX_RESULTS` | `5` | Results read per search (1 to 10) |
| `WEB_SEARCH_TRUSTED_DOMAINS` | built-in list | Comma-separated domains preferred in searches and labelled trusted (replaces the list in `web_search.py`) |

A question becomes up to three searches, and the best four pages are read whole
(a second, smaller round follows if they do not answer it). Gemini then writes one
connected answer in the form that fits (a short reply, a table, steps or a list),
with numbered citations. Code checks every sentence with a number, date, name or
quotation against the pages: what fails is rewritten once, and removed if it still
fails. While you wait, the chat says what it is doing ("Reading 4 pages…"). Sites
outside the trusted list, and forums on it, are marked unconfirmed. This does not
prove that a sentence means what the page means, or that the page is true, so open
the link when it matters.

## 📰 News

Once a day the web app fetches up to three news feeds, embeds the articles with
Gemini and stores them in the records service. Ask about what they cover ("what
changed in the latest fastapi release?", "any new programming articles?") and a
news specialist answers only from those articles. Every claim ends with a number that the server turns
into a link to the article, so the model never writes a link. Every other news or
current-events question still goes to web search. News is off while `NEWS_FEEDS`
is empty.

Feeds are untrusted: they are parsed with `defusedxml`, limited to 2 MB, 10 seconds
and 3 redirects, and article text is only ever data, never instructions. The
articles are public and shared by all users, so they have no owner column.

| Variable | Default | Purpose |
|---|---|---|
| `NEWS_FEEDS` | empty (off) | Up to three feed URLs, `http` or `https`, separated by spaces or commas (for example a GitHub `https://github.com/<owner>/<repo>/releases.atom` and `https://dev.to/feed`). A repeated URL is read once. The app refuses to start with more than three |
| `NEWS_RUN_AT` | `06:00` | Local time after which the day's fetch runs (`HH:MM`) |
| `NEWS_TIMEZONE` | `LOG_TIMEZONE`, else `UTC` | IANA zone for "today" and `NEWS_RUN_AT` |
| `NEWS_RETENTION_DAYS` | `14` | Articles older than this (by fetch time) are deleted after each run |
| `NEWS_MAX_ARTICLES_PER_RUN` | `30` | Newest articles stored per run, for each feed |
| `NEWS_MAX_EMBEDS_PER_DAY` | `60` | Gemini embedding calls per local day (counted in memory, so a restart resets it) |
| `NEWS_MAX_TEXT_CHARS` | `4000` | Stored and embedded text per article |

A feed that fails is skipped and not retried the same day.

A read-only **News** tab in the sidebar (shown while `NEWS_FEEDS` is set) lists what was fetched, newest first, with the last run day and how many articles are stored and indexed. Open a row for its text and a link to the article.

## 📚 Documents

With `DOCUMENTS_ENABLED=1` a **Documents** button under the sidebar's tabs opens a screen to upload,
search by title, view, replace, rename and delete PDF, `.txt` and `.md` files. The attach button in the chat offers
**Add to Documents** too. Ask "what does my lease say about pets?" or "summarise the handbook".

A separate **rag** service owns them, in its own encrypted file (`rag.db`): it extracts the text, cuts it
into passages, asks Gemini for an embedding of each and keeps the vectors in
[Qdrant](https://qdrant.tech). Searches combine vectors and keywords.

- **View** opens a PDF inside Luma, and a source in a reply opens it at the cited page. PDFs are kept,
  encrypted, in a second file (`rag-files.db`) with its own backup. Once that is full, a PDF is still
  added and searched, without **View**. One uploaded before files were kept gains it when the same
  PDF is uploaded again. Of `.txt` and `.md` files only the text is kept.
- **Replace** swaps in a newer version. The old one answers until the new one is ready, and stays if the
  new file fails. Passages that did not change need no new Gemini call. Sources in older replies then
  say that the document was replaced.
- **Tables** in PDFs and `.md` files are kept as rows and columns: a long one is cut between rows, each
  passage repeats the column names, and an empty cell stays empty. A source shows it as a grid. Pages
  with side-by-side columns are read one column after the other. `DOCUMENT_LAYOUT=0` turns this off for new PDFs.
- When a PDF table is not certain, it is kept as plain text instead of guessed. That is common for tables without lines whose cells
  wrap or stand very close together. Column names over several columns, or made of years, are kept as an ordinary row.
  A table that goes on over the page keeps its column names there, except from a page that starts with a row of only
  words. A two-column table without numbers, such as a form, has no column names.
  Spreadsheets, and tables inside pictures, are not read.
- A document uploaded before tables were read keeps its old passages. Delete it and upload it again to get the new ones.
- Scanned PDFs have no text and are marked **No text**.
  When only some pages are scans or full-page pictures, the document says how many were not read, and so does
  an answer that finds nothing. Pictures on a page that also has text are left out without a note.
- Passages are sent to Gemini. On its free tier Google may use them to improve its products.
- Qdrant holds vectors and ids, never text. If it is down, search uses keywords; if it is emptied, it is
  refilled from `rag.db` without new Gemini calls. Every result is checked in `rag.db` first.
- Without Compose, run `make rag` and a Qdrant server, and set `QDRANT_URL`.
- With `QDRANT_URL=:memory:` there is no Qdrant: searches compare the vectors `rag.db` keeps. Render uses
  this, as it needs no account and little memory. To move to Qdrant Cloud, set `QDRANT_URL` and
  `QDRANT_API_KEY`; it is filled from `rag.db` without new Gemini calls.
- Replies keep what they quoted from a document that is deleted later.

| Variable | Default | Purpose |
|---|---|---|
| `DOCUMENTS_ENABLED` | `0` | `1` shows Documents and lets the assistant search them (app; on Render it also starts the service) |
| `RAG_TARGET` / `RAG_BIND` / `RAG_DB_PATH` | `127.0.0.1:50054` / same / `rag.db` | Where the app finds the service, where it listens, its database file |
| `RAG_FILES_DB_PATH` | `rag-files.db` | The kept PDFs |
| `DOCUMENT_FILES_USER_BYTES`, `DOCUMENT_FILES_TOTAL_BYTES` | `25000000`, `100000000` | PDFs kept per user and in all. Each added PDF uploads the whole file to the backup again |
| `QDRANT_URL`, `QDRANT_API_KEY` | none | The Qdrant server (the key only for Qdrant Cloud), or `:memory:` for none |
| `DOCUMENT_MAX_BYTES`, `DOCUMENT_MAX_PAGES`, `DOCUMENT_MAX_CHUNKS` | `4000000`, `50`, `300` | One file: size, PDF pages, passages |
| `DOCUMENT_LAYOUT` | `1` | `0` reads new PDFs as plain text, without tables and page columns (rag) |
| `DOCUMENT_MAX_PER_USER`, `DOCUMENT_MAX_CHUNKS_PER_USER`, `DOCUMENT_MAX_TOTAL_CHUNKS` | `50`, `2000`, `10000` | Stored per user, and passages of all users |
| `DOCUMENT_USER_EMBEDS_PER_DAY`, `DOCUMENT_MAX_EMBEDS_PER_DAY` | `300`, `700` | Passages indexed a day (Pacific time) per user and in all; the rest wait for the next day |
| `DOCUMENT_MIN_SCORE`, `DOCUMENT_MIN_KEYWORD` | `0.57`, `0.6` | What counts as a match, measured with `scripts/evaluate_documents.py` for `gemini-embedding-001` |

## 🖼 Attachments

Attach up to 3 files to a message: PNG or JPEG images, or PDFs (text is optional
when there is a file). Use the attach button, paste a copied file or screenshot into the
message box, or drag files onto the window; on the Documents screen a drop uploads them
there instead. The type is detected from the file contents, not the name.

- A PDF can have at most `MAX_PDF_PAGES` pages (10) and the same 4 MB size limit
  as an image. Password-protected and unreadable PDFs are refused with a message.
  A PDF appears as a file chip with its page count, and opens as a download,
  never inline.
- Files are sent to Gemini only on the turn they are attached to (and when
  that message is edited or regenerated). Later turns replay saved text only.
  Gemini reads roughly 250 tokens per PDF page, so several long PDFs approach
  the `GEMINI_MAX_INPUT_TOKENS` budget (24000 by default).
- Originals are stored in the encrypted database and kept for
  `ATTACHMENT_RETENTION_DAYS`, then deleted. Uploads never sent are deleted
  after `ORPHAN_TTL_SECONDS`.
- The database, and therefore its S3 backup, grows with stored files. Deleted
  files free pages for reuse, but the file does not shrink.

| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `MAX_IMAGE_BYTES` | service, app | `4000000` | Largest file (image or PDF). Both processes read it; the browser has its own fixed 4,000,000 byte check, so raising it also needs `MAX_IMAGE_BYTES` in `frontend/src/chatStore.js` |
| `MAX_PDF_PAGES` | service | `10` | Most pages in one PDF. Only the service checks it; the browser does not |
| `MAX_IMAGES_PER_MESSAGE` | service | `3` | Files per message. The web app (`backend/orchestrator/websocket.py`) and `chatStore.js` hardcode 3 too; change all three |
| `ATTACHMENT_USER_QUOTA_BYTES` | service | `50000000` | Stored file bytes per user |
| `ATTACHMENT_GLOBAL_QUOTA_BYTES` | service | `500000000` | Stored file bytes in total |
| `ATTACHMENT_RETENTION_DAYS` | service | `90` | Days before a file is deleted |
| `ORPHAN_TTL_SECONDS` | service | `3600` | Seconds before an unsent upload expires |

Not yet checked: whether a 4 MB upload passes the Vercel `/api` proxy, which may
cap proxied request bodies.

## ☁️ Free Deploy (Vercel + Render + Backblaze B2)

Everything runs on free tiers ($0, no credit card):

| Part | Host | Notes |
|------|------|-------|
| Frontend | Vercel Hobby (`frontend/`, `vercel.json`) | `/api/*` is proxied to Render, so the session cookie is first-party on `*.vercel.app` |
| API + gRPC service | Render Free (`render.yaml`) | `deploy/start.sh` runs both processes in one container |
| Database | SQLite (SQLCipher) + Backblaze B2 | Render Free has no disk: `backend/chat/db_backup.py` restores the encrypted file on start and uploads a snapshot every 60 s and on shutdown, through the small client in `backend/s3_store.py` |

- **WebSocket:** Vercel cannot proxy WebSockets, so the page fetches a 30-second,
  single-use ticket from `POST /api/ws-ticket` (through the proxy, cookie
  included) and connects straight to `wss://<render>/ws?ticket=…`. Set
  `VITE_WS_URL=wss://<render-host>/ws` on Vercel and
  `ALLOWED_ORIGINS=https://<project>.vercel.app` on Render.
- **Rate limits:** set the same `PROXY_SHARED_SECRET` on Render and Vercel (generate one with
  `openssl rand -hex 32`), then redeploy both. `vercel.json` sends it with `/api` requests.
- **Spin-down:** Render Free sleeps after 15 idle minutes, which would pause task
  reminders. Ping `/api/health` every 5–10 minutes (cron-job.org or UptimeRobot,
  plus `.github/workflows/keep-awake.yml` with repo variable `BACKEND_HEALTH_URL`).
  One service running all month stays within Render's 750 free hours.
- **Data loss window:** at most the last ~60 s of writes if the container
  crashes without a clean shutdown.

## 🔁 Continuous Integration

`.github/workflows/ci.yml` runs on every pull request and push to `main`:

1. **Backend** — installs locked dependencies, checks the generated gRPC code
   matches `chat.proto` (`make proto`), and runs `pytest`.
2. **Frontend** — runs the Vitest/jsdom tests in `frontend` and builds it.
3. **Docker** — builds the image, smoke-tests its imports, and validates
   `compose.yaml`. Pushes to `main` and `v*` tags also publish the image to
   `ghcr.io/<owner>/<repo>`.

CI needs no secrets of its own: tests use a throwaway database key.

## 🧪 Testing

Run the test suite (set any `DATABASE_KEY` first, or put one in `.env`):

```bash
DATABASE_KEY=test-key make test
```

Frontend (React + Vite, needs Node 22):

```bash
cd frontend && npm ci
npm test          # Vitest + jsdom
npm run dev       # dev server on :5173, proxies /api and /ws to :8000
npm run build     # writes frontend/dist, which FastAPI serves on :8000
```

Regenerate gRPC files after modifying the Protocol Buffer definitions:

```bash
make proto
```

## 📄 License

This project is currently available for personal and educational use.
