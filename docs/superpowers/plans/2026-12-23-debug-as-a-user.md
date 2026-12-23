# Debug Luma as a Real User: Test Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to work through this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use every part of Luma in a real browser the way a person would, and produce a ranked list of reproduced bugs.

**Architecture:** A second, throwaway copy of the stack runs on port 8001 with its own empty data, so the real accounts on port 8000 are never touched. A small Playwright script outside the repo drives Chromium, takes screenshots and records browser errors. Each finding is reproduced, matched to its log lines, then ranked.

**Tech Stack:** Docker Compose, Chromium (already in `~/.cache/ms-playwright`), `playwright-core` installed in the session scratchpad, live Gemini and Tavily.

**Spec:** the user's request ("act as the real user, find bugs and rank them"); expected behavior comes from `CLAUDE.md`.

## Global Constraints

- **Find and rank only.** No application code changes. Fixes are a separate step, after the user has seen the ranking.
- Never read or print `.env` or `*.pem`. Compose reads `.env` itself.
- Never stop, rebuild or sign in to the `chat-app` stack on port 8000. Never test the live site.
- **Quota:** at most 70 chat messages and 8 web searches. At 2 to 4 model calls a message that is about 140 to 280 of the 500 free Gemini calls a day, which the port 8000 app shares. Leave 6 s between messages. At the first "assistant is busy" reply wait 60 s; at a second in a row, stop live messages and do the tasks that need none.
- Only made-up content in accounts, messages and files.
- The report and screenshots go in `eval_results/user-debug-2026-12-23/` (git-ignored). The repository is public, so no security finding goes in a tracked file.
- Report what was not checked. An unchecked screen is never listed as working.

## Review Focus

Most likely to hurt a person, so test these first if time or quota runs short:

1. Work lost: reply, typed text or draft gone after Stop, reload, a lost connection or an expired session (Tasks 3, 8).
2. The reply says something was saved, changed or deleted and the data disagrees (Tasks 4, 5).
3. One user sees or changes another user's data (Task 7).
4. Wrong day or amount near midnight, across timezones or in totals (Tasks 4, 5).
5. A screen that cannot be used on a phone or by keyboard (Task 9).

## How findings are recorded and ranked

Each finding in `report.md` has: id, title, rank, steps, expected, actual, how often (for example 2 of 3), screenshot, trace id, suspected `file:line`, and whether `CLAUDE.md` already lists it under "Known defects".

- **Reproduce before recording.** Interface bugs: twice. Model behavior: three tries, reported as a rate. Seen once only goes in a separate "Seen once" list.
- **Check the data, not the reply.** After every change in chat, compare the reply with the card and with the sidebar after a reload.

| Rank | Meaning | Example |
|---|---|---|
| P0 | Data lost or shown to the wrong person; app unusable | Another user's note opens |
| P1 | A main feature fails or misleads, with no easy way round | "Task added", but no task exists |
| P2 | A feature fails in some cases, or there is a way round | Undo fails after a reload |
| P3 | Cosmetic or confusing wording | Text overlaps at 390 px |

Within a rank: how many users would meet it, then how often it happens, then whether the user gets any sign of it.

---

### Task 1: Separate stack and browser driver (0 messages)

**Files (none in the repo's tracked tree):**
- Create: `<scratchpad>/qa/override.yaml`, `<scratchpad>/qa/qa.mjs`
- Create: `eval_results/user-debug-2026-12-23/report.md`, `shots/`

- [ ] **Step 1: Write `override.yaml`**

```yaml
services:
  auth: {image: "chat-app:qa"}
  records: {image: "chat-app:qa"}
  rag: {image: "chat-app:qa"}
  service: {image: "chat-app:qa"}
  app:
    image: chat-app:qa
    ports: !override ["127.0.0.1:8001:8000"]
    environment:
      ALLOWED_ORIGINS: http://localhost:8001
      ADMIN_USER_IDS: "1"
      DAILY_MESSAGE_LIMIT: "30"
      NEWS_RUN_AT: "00:00"
      NEWS_MAX_ARTICLES_PER_RUN: "10"
      NEWS_MAX_EMBEDS_PER_DAY: "10"
```

- [ ] **Step 2: Start it.** With `QA="docker compose -p luma-qa -f compose.yaml -f <scratchpad>/qa/override.yaml"`, run `$QA build service`, then `$QA up -d`. Expected: `curl localhost:8001/api/health` gives 200, and `docker compose ps` still shows the port 8000 stack up with its old start time.
- [ ] **Step 3: Write `qa.mjs`** on `playwright-core`, launching the cached Chromium by `executablePath`, timezone `Asia/Kathmandu`. It exports `open(user, {width, height})`, `send(page, text)` (returns once the reply has ended) and `shot(page, name)`. It logs console errors, uncaught exceptions, and every response of 400 or above with its `X-Trace-Id`. Reuse the saved login: login is limited to 10 per 15 minutes and sign-up to 5.
- [ ] **Step 4: Prove the driver works.** Register `qa_admin` (id 1, so an admin with no daily limit), `qa_maya` (the everyday user) and `qa_other`. Screenshot the empty home screen and look at it.

### Task 2: First visit and account (0 messages)

- [ ] Sign up with a 2-letter name, a name with spaces, a 7-character password and a taken name. Each gives a message a person can act on, and the typed name stays.
- [ ] Sign in with a wrong password; sign out; press Back. No private content shows after sign-out.
- [ ] Double-click Sign up and Sign in. One account, no error flash.
- [ ] Change the password with a second browser signed in. The second is signed out, the first is not, and the old password stops working.
- [ ] Open every sidebar tab as a new user. Each has a useful empty state, and there are no console errors.

### Task 3: Chatting (about 14 messages)

- [ ] Ask an ordinary question, then a follow-up that depends on it. Text streams, stays after a reload, and the title reads well.
- [ ] Ask for a table, a code block and a list. Send `<img src=x onerror=alert(1)>`. Nothing runs and the layout holds.
- [ ] Press Stop early, and again late in a long reply. The text shown at Stop is the text after a reload.
- [ ] Edit an earlier message; Regenerate; Regenerate then Stop. History matches what the screen promised.
- [ ] Reload in the middle of a reply. It carries on or appears complete, once.
- [ ] Start a reply, move to another chat, come back. Nothing lands in the wrong chat.
- [ ] Open the same chat in two tabs and send from one. The other does not break when used next.
- [ ] Send blank text, a 10,000-character message, emoji and Nepali text; press Enter twice fast. One message each, or a clear refusal.
- [ ] Search titles, delete a chat, open its old `?chat=` address, then use Back and Forward.

### Task 4: Notes, memories and tasks (about 16 messages)

- [ ] Add a note, a memory and a task by chat. Use Edit and Undo on each card; compare with the sidebar after a reload.
- [ ] "Remind me tomorrow at 5pm to call the bank", "pay rent on Friday", "submit the form on 31 February". Check the stored day and time, the 9:00 AM default for a day alone, and that the impossible date is questioned.
- [ ] Paste a list of 8 tasks. All 8 are there; undo one, then Undo all.
- [ ] Change a task by chat, edit it in the sidebar, then press the chat card's Undo. It refuses and says why.
- [ ] "Delete my dentist task", then Keep; again, then Delete. "Delete all my notes" waits for the card.
- [ ] "Delete number 3" after a list. It picks the right one or asks.
- [ ] Tick and untick a task in the sidebar and in the chat's task card. Both agree.
- [ ] Regenerate a reply that added a task. No duplicate.
- [ ] Ask about something only a memory holds, in a new chat.

### Task 5: Journal, trackers and books (about 16 messages)

- [ ] Describe a day; Save the card. Describe another; edit the card, then Save. A third; Dismiss, reload, and it stays gone.
- [ ] Answer a journal card with a typed "yes", then try "yes please" on another.
- [ ] Leave a card pending and send an unrelated message. What happens to the card is clear to the user.
- [ ] "Spent 450 on lunch and 1200 on groceries", "ran 5 km in 28 min", "spent four fifty on tea", "paid 20 euros". Check amounts, units, and the refusals' wording.
- [ ] "No, lunch was 540". The right record changes.
- [ ] "How much did I spend this month?" Add the saved records by hand and compare with the reply and the sidebar total.
- [ ] Add a book, change its rating, ask what was read this month, delete it.
- [ ] Ask the journal what happened on a day with an entry and on one without. Nothing is invented.
- [ ] Double-click Save on a card. One record.

### Task 6: Files, documents, news and web (about 14 messages, 8 searches)

- [ ] Attach a PNG and a short PDF and ask about each. Try a 5 MB image, a text file renamed `.png`, an 11-page PDF and four files at once. Each refusal says why.
- [ ] Paste a screenshot; drop a file on the window; remove one before sending.
- [ ] Upload `docs/rag-test/juniper-house-handbook.pdf` to Documents. Watch the status reach ready, then ask 4 questions from `docs/rag-test/questions.md`, one of which it cannot answer. Open a source, and the PDF viewer.
- [ ] Rename, replace and delete the document. An old source link says what happened to it.
- [ ] News tab: open an article, filter by source. Ask "latest news". The links open the right articles.
- [ ] Ask a current-events question, today's weather in Kathmandu, and one with no good answer. Open each cited page and check it supports the sentence.

### Task 7: Privacy between users and admin (about 4 messages)

- [ ] As `qa_other`, request `qa_maya`'s chat, note, task, journal entry, attachment, document, PDF and passage by id. Every one is 404 or 409, never data, and nothing changes for `qa_maya`.
- [ ] As `qa_other`, ask the assistant for `qa_maya`'s notes and tasks.
- [ ] Usage page: a non-admin gets 404. As admin, the counts match the messages sent, blocking `qa_other` shows them a clear message, and unblocking works. Reset `qa_other`'s password and sign in with it.
- [ ] `$QA logs` holds none of the marker text used in the messages (`zebra-qa-7731`).

### Task 8: When things go wrong (about 6 messages)

Only on the `luma-qa` stack.

- [ ] Go offline during a reply, then online. The connection status is honest and the reply is recovered.
- [ ] `$QA stop records`, then open Notes and ask to add a task; `$QA start records`. The error is readable, nothing is falsely reported as saved, and it recovers without a reload. Repeat with `rag` (chat must still work) and `service`.
- [ ] `$QA restart app` during a reply. The typed message is not silently lost.
- [ ] Leave a tab idle for 16 minutes with text in the box, then send. The user returns to sign-in and is told why; note whether the text survives.
- [ ] Send 11 messages within a minute at the end of the run, stopping each at once. The limit's message is clear. (Skip if the message budget is spent, and say so.)

### Task 9: Phone, keyboard and looks (0 messages)

- [ ] Visit every screen and every card type at 390, 768 and 1440 px. Look at each screenshot for overflow, clipped text and buttons out of reach.
- [ ] Sign in, send, open a tab, edit a note and delete it by keyboard alone. Focus is visible, dialogs hold focus, and Escape closes them.
- [ ] Repeat the main screens at 200% zoom and in dark mode (`prefers-color-scheme`).
- [ ] Set the browser to `America/Los_Angeles`, then to the old alias `Asia/Katmandu`. Task times and "today" follow it.

### Task 10: Confirm, find the cause and rank

- [ ] **Step 1:** Reproduce every finding again from a clean chat. Drop or move to "Seen once" what does not repeat.
- [ ] **Step 2:** For each P0 to P2, follow the trace id through `$QA logs` and read the code to name the suspected `file:line`. Mark it "confirmed" or "suspected".
- [ ] **Step 3:** Merge findings with one cause, compare with "Known defects" in `CLAUDE.md`, and rank with the table above.
- [ ] **Step 4:** Finish `report.md`: ranked table first, then details, "Seen once", known defects met, and what was not checked (web push delivery, Render, Vercel, Safari and Firefox at least). Record messages and searches used.
- [ ] **Step 5:** Run `$QA stop`. Removing its containers and data (`down -v`) deletes a stack, so ask the user first.
- [ ] **Step 6:** Give the user the ranked list and a recommendation of what to fix first. Each fix then starts with a failing test, as `CLAUDE.md` requires.
