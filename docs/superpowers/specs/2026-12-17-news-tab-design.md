# News tab: see what was fetched

**Size:** small change (a read-only sidebar tab on the existing news store). Approved in conversation 2026-12-17.

## Intent
The daily news fetch (plan `2026-12-17-news-rag.md`) works, but the only ways to see what it stored are asking in chat or querying the encrypted database. The user wants a place in the app to confirm the fetch worked and to see what the assistant can answer from. "A dashboard", read as a News tab in the sidebar library.

## Goals
- Show the stored articles, newest first: date, title, and on opening a row, its text and an "Open release" link.
- Show a status strip: the feed, the last run day, how many articles are stored, how many have a vector.
- Look and behave like the other library tabs (`ItemRow`, "Show more", reloads).

## Non-goals
- No edit or delete (the articles are shared by all users).
- No refetch button.
- No "failed today" or "embeddings used today": those live only in the worker's memory and the logs, so showing them would mean saving them first.
- No per-user feeds, search box or charts.

## Anti-goal
Anything that lets a user change or reach past the shared articles. The route is read-only and shows article text and links only, never the feed URL's credentials (there are none) or logs.

## Constraints
- The tables have no `user_id` on purpose (shared public articles). The new reads are user-called RPCs (not token-only), like `SearchNews`.
- The tab appears only while `NEWS_FEEDS` is set; the web app knows this from its own setting, so the route answers `{"enabled": false}` otherwise (same shape as books).
- Article text is untrusted web text. The browser renders it as plain text, never HTML or Markdown; the link is shown only for `http`/`https` URLs (already guaranteed on write).
- New RPC field numbers only; `make proto` must leave `backend/generated/` unchanged.

## Approaches considered
1. **News tab in the sidebar library (chosen):** reuses the list pattern, loads when first opened, no new page or router.
2. A separate dashboard page with charts: more to build and style, and a new navigation concept for a store of 10 rows.
3. An artifact or external dashboard: cannot reach the encrypted database from outside, so it would need an export route anyway.

## Design
- **Records:** `ListNews(Page) -> NewsList{articles: NewsArticleOut, total, indexed, last_run_day}` read-only, newest first (published, else fetched). `NewsArticleOut{id, source, url, title, text, published_at, has_vector}`. A vector counts only if it matches the article's current content hash.
- **Web app:** `GET /api/news?limit&offset` in a new router: `{enabled, feed, articles, total, indexed, last_run}`; `feed` is the subject name already derived for the router (`news_subject`), not the raw URL.
- **Frontend:** `news` entry in `LIBRARY_SECTIONS` and the section table (paged, read-only, `enabled` flag like `booksEnabled`); a `NewsList` component (title row opens to text and link, status strip on top); no `SECTION_FOR_TOOL` entry (the chat only reads news).
- **Tests first:** records list and status, route (enabled off/on, paging), frontend list and status strip.
- **Docs:** CLAUDE.md (architecture row, sidebar library line), README feature line.

## Left to the builder
Exact CSS reuse, the empty state wording ("No news fetched yet."), and the row's text cut (use the same cut as other lists).
