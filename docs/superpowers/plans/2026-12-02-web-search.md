# Web Search With Sources Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task (user instruction: no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `web` specialist in supervisor mode that answers from Tavily results with linked sources and cannot be driven by what a web page says.

**Architecture:** The router hands off a self-contained question. The `web` node, in code, checks quotas and calls Tavily, makes ONE tool-less Gemini call over that question and the results, and builds the reply itself from the returned JSON.

**Tech Stack:** Python 3.12, `httpx` (already installed through google-genai; now declared), google-genai, LangGraph, SQLite + SQLCipher, pytest.

**Spec:** `docs/superpowers/specs/2026-12-02-web-search-design.md` (approved 2026-12-02).

## Global Constraints

- Supervisor mode only. The single-agent graph gains nothing.
- The reading call has no tools, no chat history, no attachments: only the router's question, today's UTC date and the numbered results.
- Raw result text stays in local variables of the web node: never in graph state, checkpoints, history or logs.
- The reply is composed by the backend. Nothing from the reading call is streamed. Links come only from Tavily's `http`/`https` URLs; no URL, link or email from the model's text or a title survives.
- Tavily (verified at docs.tavily.com on 2026-12-02): `POST https://api.tavily.com/search`, `Authorization: Bearer <key>`, body `query`, `search_depth: "basic"` (1 credit), `max_results`; response `results[].{title,url,content}`; free plan 1,000 credits a month.
- Settings, read per request: `TAVILY_API_KEY`; `WEB_SEARCH_DAILY_LIMIT` 20; `WEB_SEARCH_MONTHLY_LIMIT` 800; `WEB_SEARCH_MAX_RESULTS` 5. Question cap 400 characters, 1,500 characters per result, answer cap 2,000, title cap 120.
- At most one web hand-off per turn. One Tavily request, retried once only on a transport error or 5xx.
- Any failure gives the fixed reply `Web search is unavailable right now.` (quota: `You have reached the web search limit. Try again later.`) and does not fail the turn. Stop and the turn time limit still end it.
- Never read or print `.env`. No commit or push without the user asking.

## Review Focus

- A result or title containing a Markdown link, reference link, autolink, entity-encoded or backslash-escaped URL, `www.` address or email yields no clickable link except Tavily's own URLs.
- A Tavily result with a `javascript:`/`data:` URL, credentials in the URL, or missing fields is dropped.
- Non-JSON, truncated or wrong-shaped model output gives the fixed message, never raw model text.
- A mixed turn (web plus tasks) completes the tasks work when web search fails.
- Two concurrent searches cannot both take the last quota slot.

---

### Task 1: Search client, quota, tripwire and reply composer

**Files:** Create `backend/service/web_search.py`, `tests/service/test_web_search.py`; modify `backend/service/db.py` (`web_searches` table, `reserve_web_search`), `pyproject.toml`/`uv.lock` (`uv add httpx`), `backend/service/gemini_chat.py` and `tests/service/test_gemini_chat.py` (remove `detect_prompt_injection`).

**Interfaces (produces):**
- `db.reserve_web_search(user_id: int, daily_limit: int, monthly_limit: int, now: int | None = None) -> bool` (UTC day and month, one `BEGIN IMMEDIATE` transaction, counts attempts, prunes rows older than 40 days).
- `web_search.Result(title: str, url: str, content: str)`; `async search(question: str, api_key: str, max_results: int, transport=None) -> list[Result]`; raises `web_search.SearchError`.
- `web_search.looks_like_instructions(text: str) -> bool` (logging only).
- `web_search.clean_text(text: str) -> str`; `web_search.compose_reply(answer: str, used: list[int], results: list[Result]) -> str | None` (None when the cleaned answer is empty).

- [ ] Write failing tests: request shape and Bearer header (httpx `MockTransport`); bad URLs and fields dropped; one retry on 5xx and transport error, none on 401/429/432; quota daily, monthly, per user, concurrent; composer attack strings; tripwire.
- [ ] Run, see them fail. Implement. Run, see them pass.

### Task 2: The web specialist node and routing

**Files:** Create `backend/service/gemini/agent/web.py`, `backend/service/prompts/agents/web.txt`, `tests/service/test_web_agent.py`; modify `agent/supervisor.py` (transfer, routing, at most one web step, `after_web`), `agent/graph.py` (node and edges), `prompts/agents/router.txt`.

**Interfaces:** consumes Task 1; produces `web.web_node(state, config) -> dict`; `supervisor.ROUTABLE = SPECIALISTS + ("web",)`.

- [ ] Write failing tests with the fake Gemini of `test_supervisor.py`: hand-off answers with sources; the reading call has no tools, a JSON schema, and only question plus results (no history); injected result text runs no tool and leaves no outside link; raw text in no checkpoint row; missing key, quota, search error, Gemini error, bad JSON, truncated output give the fixed replies; web plus tasks; only one web search per turn; Stop during search raises `TurnStopped`; tripwire logs and does not block; single mode has no `transfer_to_web`.
- [ ] Run, see them fail. Implement. Run, see them pass.

### Task 3: Settings and docs

**Files:** `compose.yaml`, `render.yaml` (`TAVILY_API_KEY` with `sync: false`), `README.md`, `CLAUDE.md` (agent section, configuration, remove the stale `detect_prompt_injection` entry, known limits).

- [ ] Edit; validate compose; run `DATABASE_KEY=test-key make test`, `cd frontend && npm test && npm run build`, `make proto` unchanged.
- [ ] Check composed attack replies through the real Markdown renderer: the only anchors are source URLs.
