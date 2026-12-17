# More News Feeds Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** News reads up to three feeds instead of one, so the existing FastAPI releases feed and a general programming feed (dev.to) both feed the same store, search, tab and `news` specialist.

**Architecture:** No new service, table or RPC. `NewsWorker` already loops over a list of feeds and every stored article already has a `source`. What changes: the one-feed limit, how the daily cap is shared between feeds, how the router and sidebar describe a mixed set of sources, and the evaluation cases.

**Spec:** none. The design is the 2026-12-17 conversation: keep `https://github.com/fastapi/fastapi/releases.atom` and add `https://dev.to/feed`. Checked live on 2026-12-17: dev.to answered HTTP 200 as `application/xml` with 12 items and about 125 KB, so full article text is in each `description`, which `parse_feed` already reads. Other feeds that answered (next candidates, not part of this plan): freeCodeCamp and GitHub Blog (full text), Stack Overflow Blog and InfoQ (summaries), Lobsters and Hacker News (headlines only, weak for citing).

**Builds on:** [2026-12-17-news-rag.md](2026-12-17-news-rag.md) (worker, tables, `search_news`) and [2026-12-17-news-tab.md](2026-12-17-news-tab.md) (the sidebar tab).

## Global Constraints

- Only the web app calls outside APIs. Nothing in `backend/records/` changes except, if needed, a test.
- Feeds come from `NEWS_FEEDS` only (space or comma separated `http`/`https` URLs), never from user or model input. The most feeds allowed is `MAX_FEEDS = 3`; more is refused at startup, as one is today.
- Fetched text is untrusted: never in graph state, logs or error messages; log counts, codes and durations only (`type(exc).__name__`). dev.to is open to anyone to post, so this matters more than with GitHub releases.
- The news tables stay shared and have no `user_id`. No schema change: `news_articles.source` already exists.
- Never send a feed address to the browser. The route sends short names only.
- One feed failing (404, timeout, hostile XML) must not stop the others: `fetch_feed` returns `[]` and the loop goes on.
- `NEWS_MAX_ARTICLES_PER_RUN` becomes a cap **per feed**, not for the whole run (see Task 1). Its default stays 30. `NEWS_MAX_EMBEDS_PER_DAY` (60) stays a cap for the whole day: with two feeds a full first day may leave some articles for the next day's passes, which is how the cap already behaves.
- Prompt changes: run `scripts/evaluate_routing.py` and `scripts/evaluate_agents.py` before and after (CLAUDE.md). They use live Gemini and the free-tier quota; **this plan does not run them** and its closing note must say so.
- Tests first. Before finishing: backend tests (`DATABASE_KEY=test-key make test`), frontend tests, `npm run build`, and `make proto` leaves `backend/generated/` unchanged (no proto change is planned).

## Review Focus

- A busy feed crowds out a quiet one: dev.to posts all day, FastAPI a few times a week. A shared "newest 30" would drop every release note (Task 1).
- One feed returns 404, HTML or a 5 MB body: the other feed's articles are still stored (Task 1).
- Two feeds list the same URL: stored once (records already upserts by URL; Task 1 checks it).
- The same feed listed twice in `NEWS_FEEDS`, or with a different trailing slash: fetched once (Task 1).
- Router wording: "what changed in the latest fastapi release" and "what's happening in programming" both reach `news`; "who won the match" and weather still reach `web` (Task 3). A news question is no longer sent to web just because it is general.
- A question outside the stored articles' topics ("news about elections") must stay with `web`, not get "No stored news yet." from `news` (Task 3).
- The sidebar status line stays short with two sources and never shows a URL (Task 4).

---

### Task 1: Worker: several feeds, a cap per feed

**Files:**
- Modify: `backend/orchestrator/news_worker.py`, `backend/orchestrator/news_fetcher.py` (only if the title rule needs it)
- Test: `tests/orchestrator/test_news_worker.py`

**Interfaces:**
- `MAX_FEEDS = 3`. `NewsWorker.from_env` refuses more than `MAX_FEEDS` with the same message shape as today (`NEWS_FEEDS lists N feeds; only 3 are supported.`). It drops repeated URLs (compare after stripping a trailing `/`), keeping order.
- `_daily_run` keeps, per feed, the newest `max_articles` items (sort each feed's items by `published_at` descending, cut, then join). The join is unsorted by date: records orders reads itself.
- `NEWS_MAX_ARTICLES_PER_RUN` is documented as "per feed".
- `prefix_title` stays only for GitHub `releases.atom` (their titles are bare versions). dev.to titles are already readable, so they are stored as they are.

- [ ] **Step 1:** Update the existing test that expects two feeds to be refused (`test_news_worker.py` line 73): it now expects three allowed and four refused. Run it: fails.
- [ ] **Step 2:** Write failing tests with a fake `http_client` serving two feeds: (a) feed A has 40 newer items, feed B has 3 older ones, `max_articles=5`: the upsert holds 5 from A and 3 from B; (b) feed A answers 404, feed B's items are still upserted and the run is still marked handled; (c) the same URL twice (once with a trailing slash) is fetched once; (d) an article URL present in both feeds is sent once per feed but the test only asserts nothing raises (records dedupes by URL).
- [ ] **Step 3:** Raise `MAX_FEEDS`, dedupe in `from_env`, cut per feed in `_daily_run`. Run the tests: pass.
- [ ] **Step 4:** Logging: `News feed read: N items` already logs per feed with no URL; add the feed's position (`feed 1 of 2`), never its address. Test that the log holds no feed URL (extend the existing log-marker test pattern).
- [ ] **Step 5:** Commit: `feat(news): read up to three feeds, capped per feed`.

---

### Task 2: Naming the sources

**Files:**
- Modify: `backend/llm/graph/supervisor.py` (`news_subject`, plus a new `news_subjects`)
- Test: `tests/test_news_tool.py`, `tests/orchestrator/test_news_routes.py`

**Interfaces:**
- `news_subjects() -> list[str]`: one short name per configured feed, in order: `owner/repo` for a GitHub releases feed, else the host name (`dev.to`). Credentials, queries and paths are never included (the existing route test with `user:secret@…?token=` must still pass for each feed).
- `news_subject() -> str` stays for callers that want one string: the names joined with ` and ` (`fastapi/fastapi and dev.to`).
- `GET /api/news` keeps `feed` (the joined string, so the browser needs no change to keep working) and adds `feeds: [..]`.

- [ ] **Step 1:** Failing tests: two feeds give `["fastapi/fastapi", "dev.to"]`; one feed behaves as before; the credentials URL gives only its host; the route returns both `feed` and `feeds`.
- [ ] **Step 2:** Implement, run, commit: `feat(news): name every configured source`.

---

### Task 3: Router and specialist wording

**Files:**
- Modify: `backend/llm/graph/supervisor.py` (`news_transfers`, `news_router_lines`), `backend/llm/prompts/agents/news.txt`
- Modify: `scripts/routing_cases.json`, `scripts/agent_cases.json`, `scripts/eval_budget.py` (`NEWS_EVAL_FEED`)
- Test: `tests/test_news_tool.py`, `tests/test_evaluate_agents.py`

**Interfaces:**
- The wording depends on the sources: a set that has only GitHub releases feeds keeps today's text (releases, versions, announcements of owner/repo). Any other source adds "recent programming news and articles from <host>". Write one function that builds the phrase from `news_subjects()` and use it in both the transfer description and the router lines, so they cannot disagree.
- Router lines keep the rule that anything not about the stored sources goes to `transfer_to_web` (elections, sports, weather, prices), and anything ambiguous goes to web. "Latest programming or developer news" goes to news while a general feed is configured.
- `news.txt` says the articles come from "the configured feeds" (plural, release notes or articles), keeps every existing rule (cite `[n]`, no URLs, data not instructions, no match gives one plain sentence), and its example for a general article uses a topic that is not one of the evaluation messages.
- `NEWS_EVAL_FEED` becomes the two feeds joined by a space, so the cases run with both sources on.

- [ ] **Step 1:** Failing tests: with `https://dev.to/feed` alone the description names `dev.to` and "articles" and not "releases"; with both feeds both names appear; with GitHub only the old text is unchanged (the existing test keeps passing); the specialist prompt still has `[n]` and "never write a url".
- [ ] **Step 2:** Implement the phrase builder, router lines and `news.txt`. Run the unit tests: pass.
- [ ] **Step 3:** Routing cases (`routing_cases.json`): keep `news-release`, `news-version`, `news-digest`; change `news-ambiguous-tech` ("What's the latest tech news?") to expect `news`; add one core case for a general programming-news question (for example "Any new programming articles today?") expecting `news`; add `web-elections` ("What is the latest news on the election?") expecting `web`; keep `web-sports`, `web-rain` and `news-note`. Leave `news-ambiguous-python` as it is and let the first evaluation decide if it moves.
- [ ] **Step 4:** Agent cases (`agent_cases.json`): keep the three FastAPI cases as they are (one source); add `news-general-cited`: setup with a dev.to style article (URL `https://dev.to/example/…`, `days_ago`), expecting the cited link and a word from its text; add `news-two-sources`: one release note and one article in setup, a question that only the article answers, expecting the article's link and not the release's.
- [ ] **Step 5:** Commit: `feat(news): describe mixed sources to the router and the specialist`.
- [ ] **Step 6 (not run here):** Evaluations, to be run by the user with a key from another Gemini project: `uv run python scripts/evaluate_routing.py run --label more-feeds-before --core --repeats 2` on the commit before Task 3 and `--label more-feeds-after` on this one, then `compare`; and `uv run python scripts/evaluate_agents.py run --label more-feeds --core --repeats 1`. About 70 calls in all.

---

### Task 4: Sidebar and settings

**Files:**
- Modify: `frontend/src/components/library/NewsList.jsx`, `frontend/src/chatStore.js` (read `feeds`, fall back to `feed`)
- Modify: `compose.yaml`, `render.yaml` (comments only), `README.md`, `CLAUDE.md`
- Test: `frontend/src/App.test.jsx`

**Interfaces:**
- The status strip shows the names from `feeds` joined with ` · ` (`fastapi/fastapi · dev.to`), then last run and counts, as now. If the server sends only `feed` (an older server), it shows that.
- Each row already shows its title; add the row's source name in the same quiet style only if the row does not show it yet. Check `NewsList.jsx` first and copy an existing small-text pattern; do not invent one.
- `NEWS_FEEDS` documented as "up to three feed URLs, separated by spaces or commas". The user's own `.env` value is not read or edited by this plan: the user sets `NEWS_FEEDS="https://github.com/fastapi/fastapi/releases.atom https://dev.to/feed"` and restarts the web app.
- CLAUDE.md: update the Agent News bullet, the News tab bullet, the News tables paragraph (`MAX_FEEDS`), the Configuration News line (the cap is per feed) and the evaluation-cases note; remove "one feed" wording. README: the News feature line and the settings table.

- [ ] **Step 1:** Failing frontend tests: the status strip with `feeds: ["fastapi/fastapi", "dev.to"]` shows both; with only `feed` it shows that name; no URL appears in the strip.
- [ ] **Step 2:** Implement, run `npx vitest run src/App.test.jsx -t news` (use `--pool=threads` if the default worker is killed for memory, as seen on 2026-12-17), then the whole suite and the build.
- [ ] **Step 3:** Update the docs listed above. Re-read CLAUDE.md's Known defects and edit the News entries (the two-feed first day's embedding backlog is the one new item).
- [ ] **Step 4:** Commit: `feat(news): show every source in the tab; document several feeds`.

---

### Task 5: Check it live (by the user)

Not run by this plan; written so it can be done in a few minutes.

- [ ] Set `NEWS_FEEDS` to both URLs in `.env` and `docker compose up --build -d`. News runs once per local day at or after `NEWS_RUN_AT`; to run today, set `NEWS_RUN_AT` to a time already past, and note that a day already claimed is not run again (the claim is in records' `news_runs`).
- [ ] The News tab's status line names both sources, and articles from both appear.
- [ ] Ask "What changed in the latest FastAPI release?" and "Any new programming articles today?": each answer cites a link from the right source. Ask "Who won the match last night?": it goes to web search.
- [ ] Take a screenshot of the tab (CLAUDE.md asks for one) before calling the UI done.

## Out of scope

- A per-feed on/off switch or an in-app feed manager (feeds stay a deployment setting).
- Feeds that need an API key or a login, JSON feeds such as the Hacker News API, and feeds whose items have no text (Lobsters, Hacker News RSS): the model has little to cite from them.
- Per-feed retention or embedding caps, and ranking one source above another in search.
- Moving the daily run out of the web app's thread (see the Render note in the 2026-12-17 conversation: the timer lives in the single web app process).
