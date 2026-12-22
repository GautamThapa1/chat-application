# Tracker Follow-up Answers and Two Currencies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tracker record can be built from several short answers ("100 inr last week", "last week sunday", "for tape"), and money is stored only as `npr` or `usd`; any other currency is refused with the format to use.

**Architecture:** Library (`backend/llm/tracker_tools.py`) joins the user's answers in one clarification chain into one message; records (`backend/records/`) owns units and date words and refuses what it cannot store. The two stay equal through the existing equal-tables tests.

**Tech Stack:** Python 3.12, pytest, SQLCipher (SQLite), gRPC records service, React (TrackerCard).

**Spec:** none written; the findings below come from the live chat of 2026-12-21 and the user's decision on currencies. **This replaces the decision in `2026-12-21-tracker-corrections.md` that every currency word stays the one `money` unit.**

## What went wrong (from the chat)

| Message | What happened |
|---|---|
| "i spent 100 inr last week" | asked which day (works) |
| "last week sunday" | not "only a day" (the code's check needs just a day word), so it was read alone: no amount, so it asked "What was the 100 inr for?" |
| "for tape" | read alone: no amount, no day, so it asked "Which day was it?" |
| "sunday" | joined only with "for tape": no amount, so it asked "How much was the tape?" |

Cause: `_with_earlier_amounts` joins one earlier message and only for a bare day after "Which day was it?". The record was being built from three answers (amount, day, purpose) and each was lost.

Currency: `$`, `usd`, `inr`, `npr`, `rs` all map to one `money` unit, so a dollar is shown as rupees. Decided by the user: `$` is stored as dollars, `npr` as npr, nothing else.

## Decisions to confirm before Task 2

1. **`rs`, `rs.`, `rupee(s)` mean npr** (the app's default label is Rs and its timezone is Kathmandu). Recommended. Without this, "Rs 500" would be refused.
2. **`inr` is refused**, like `eur` or `gbp`, with the message in Task 2. (Your chat used "inr".)
3. **Old `money` rows become `npr`.** Rows logged as "$3" earlier were stored as money too and cannot be told apart, so they become npr.
4. **"last week sunday" means the most recent past Sunday**, the same as "last sunday". The alternative (that weekday in the previous Monday to Sunday week) is not worth the ambiguity; the card shows the date and can be edited.

## Global Constraints

- Records keeps its own copy of the unit tables; `backend/llm/tracker_units.py` must equal `backend/records/units.py` (`tests/records/test_normalize.py` checks it).
- The library imports nothing from `backend/records` (`tests/test_layout.py`).
- Amounts must be digits written in the user's message; units are never guessed.
- Totals are per unit and never added together (`npr` and `usd` are two units).
- Never log message text. Commit as `type(scope): summary`, one logical change each, on `main`; ask before pushing.
- A schema change needs `init_db`-style handling of an existing database and a test with an old schema (CLAUDE.md, Cross-layer changes).

## Review Focus

- Three one-fact answers in a row build one record (amount, day, purpose in any order).
- An answer that carries its own amount ("100 npr on tape") is not glued to the earlier message.
- A question that is not ours, or a new topic in between, ends the chain.
- "5 eur", "100 inr", "5 pounds": refused, record not made, the reply shows the two formats.
- An old database with `money` rows opens, keeps its ids and amounts, and reads them as npr.
- A record with `npr` and a record with `usd` in one month show two totals, never one.

---

### Task 1: Follow-up answers build one record

**Files:**
- Modify: `backend/llm/tracker_tools.py` (`_with_earlier_amounts` becomes `_with_earlier_answers`; keep `_ASKED_DAY`, add `_ASKED`), `backend/records/dates.py` (`last week <weekday>` reads as `last <weekday>`), `backend/llm/prompts/agents/trackers.txt` (fixed question wording)
- Test: `backend/llm/test_tracker_tools.py`, `tests/records/test_normalize.py`

**Interfaces:**
- Produces: `_with_earlier_answers(message: str, history: list[dict] | None) -> str`. Walks back through `history` while the last assistant message is one of our questions (`Which day`, `What was the <n> for`, `How much`); joins the user message before each, oldest first, up to 4 messages, then the current one. The current message stands alone if it contains a digit that is not part of a `YYYY-MM-DD` date.

- [ ] **Step 1: Write failing tests**
  - `test_three_answers_build_one_record`: history is the chat above (user, question, user, question, user, question); current message "sunday"; `propose_tracker_record(category="other", note="tape", amounts=[100 npr])` makes one proposal dated the most recent Sunday.
  - `test_an_answer_with_its_own_amount_stands_alone`: current "100 npr on tape" is not joined.
  - `test_a_question_that_is_not_ours_ends_the_chain` and `test_a_note_between_ends_the_chain`: an assistant message such as "Noted." in the middle stops the walk.
  - `test_at_most_four_earlier_messages_are_joined`.
  - In `test_normalize.py`: `in_message("last week sunday")` equals `in_message("last sunday")` on a Sunday and on a Monday; `"last week"` alone is still no day.
- [ ] **Step 2: Run; expect FAIL**: `DATABASE_KEY=test-key uv run pytest backend/llm/test_tracker_tools.py tests/records/test_normalize.py -n 0 -q`
- [ ] **Step 3: Implement** as in Interfaces. In `dates._DAY_WORDS` accept `last\s+week\s+<weekday>` and read it as `last <weekday>`. In `trackers.txt` give the three questions fixed wording the code matches ("Which day was it?", "What was the <amount> for?", "How much was it?") and add one example of a three-answer record.
- [ ] **Step 4: Run; expect PASS**, then `DATABASE_KEY=test-key make test`.
- [ ] **Step 5: Commit** `feat(llm): short answers to a tracker question build one record`

### Task 2: Records stores npr and usd, and refuses other money

**Files:**
- Modify: `backend/records/trackers.py` (`UNITS`: `npr`, `usd` replace `money`; CHECK list; table rebuild in `init_db`), `backend/records/units.py` (`ALIASES`, refusal), `backend/records/types.py` (unit description), `backend/proto/records.proto` (comments only, then `make proto` if CI would change generated code)
- Test: `tests/records/test_records_trackers.py`, `tests/records/test_normalize.py`, `tests/records/test_migration.py`

**Interfaces:**
- Produces: units `("npr", "usd", "km", "min", "pages", "count")`. Aliases: `npr`, `rs`, `rs.`, `rupee`, `rupees` → `npr`; `usd`, `$`, `dollar`, `dollars` → `usd`; no `inr`, `money`, `currency`. Refusal text, exactly: `Only npr and usd amounts can be logged. Ask the user for the amount like "100 npr" or "5 usd".`

- [ ] **Step 1: Write failing tests**
  - Each alias above maps to its unit; `inr`, `eur`, `gbp`, `pound`, `money`, `currency` raise `store.InvalidInput` with the exact text.
  - `test_npr_and_usd_totals_are_kept_apart`: one record each in a month, totals show two units.
  - `test_old_money_rows_become_npr` in `test_migration.py`: build an old-schema file (CHECK without npr/usd, `money` rows with ids and amounts), open it through `init_db`, expect the same record ids and `npr` amounts and a CHECK that accepts `usd`.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.** The CHECK cannot be altered, so rebuild `tracker_amounts` when its SQL lacks `'npr'` (the attachment table's `application/pdf` rebuild in chat is the pattern): copy rows with `money` renamed to `npr`, in one transaction, keeping the primary key.
- [ ] **Step 4: Run `DATABASE_KEY=test-key make test`; expect PASS.**
- [ ] **Step 5: Commit** `feat(records): store money as npr or usd, refuse other currencies`

### Task 3: The library, prompts and totals speak npr and usd

**Files:**
- Modify: `backend/llm/tracker_units.py` (same aliases, labels `Rs` for npr and `$` for usd; drop `TRACKER_CURRENCY`), `backend/llm/gemini_chat.py` (unit descriptions in `_TRACKER_FIELDS`), `backend/llm/graph/tracker_question.py` (unit words for totals questions; the fixed "valid units" reply lists npr and usd), `backend/llm/prompts/agents/trackers.txt`, `router.txt`, `system_prompt.txt` where they say `money` or `rs`, `render.yaml` and `compose.yaml` (remove `TRACKER_CURRENCY`), `scripts/agent_cases.json` (`money` becomes `npr`)
- Test: `tests/chat/test_tracker_question.py`, `backend/chat/test_trackers.py`, `tests/chat/test_system_prompt.py`, `tests/records/test_normalize.py` (equal tables)

**Interfaces:**
- Consumes: Task 2's units and refusal text.
- Produces: `tracker_units.label(unit) -> str` ("Rs", "$", "km", "min", ...) used by totals and card text.

- [ ] **Step 1: Write failing tests**: totals reply for `npr` and `usd` in one month names both ("Rs 500" and "$5", never summed); "how much in dollars?" answers with the usd total only; an unknown unit gets the fixed reply listing `npr, usd, km, min, pages, count`; the equal-tables test.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement** the changes above; the trackers prompt rule is one line: "Money is npr or usd only. For any other currency make no call and ask for the amount like '100 npr' or '5 usd'."
- [ ] **Step 4: Run `DATABASE_KEY=test-key make test`; expect PASS.**
- [ ] **Step 5: Commit** `feat(llm): trackers speak npr and usd`

### Task 4: The card and sidebar show both currencies

**Files:**
- Modify: `frontend/src/components/TrackerCard.jsx` (`unit === "money"` becomes per-unit labels; the edit form's unit choices; drop `VITE_TRACKER_CURRENCY`), the sidebar tracker list and totals in `frontend/src/components/library/`, `Dockerfile` (remove the build arg)
- Test: `frontend/src/App.test.jsx` and the library tests that mention `money`

- [ ] **Step 1: Write failing tests**: a card with `npr` shows "Rs 500", with `usd` "$5"; the edit form offers npr and usd; sidebar totals show one line per unit.
- [ ] **Step 2: Run `cd frontend && npx vitest run -t "tracker"`; expect FAIL.**
- [ ] **Step 3: Implement.** Reuse the existing `Amount (...)` label pattern and CSS classes.
- [ ] **Step 4: Run `cd frontend && npm test && npm run build`; expect PASS.**
- [ ] **Step 5: Commit** `feat(web): tracker cards show npr and usd`

### Task 5: Live checks and docs

- [ ] **Step 1:** Add agent cases (messages unlike the prompt examples): a three-answer record, "Paid 40 eur for a book" refused with the format, "5 usd for a book" and "200 npr for a bus" each drafted in their unit.
- [ ] **Step 2:** Run `uv run python scripts/evaluate_agents.py run --label followups-currencies --only trackers- --repeats 1` and the routing core set (`--core --repeats 2`); `compare` against the earlier runs. Use a key from another project.
- [ ] **Step 3: Browser smoke** (CLAUDE.md): `docker compose up --build -d`; repeat the chat above, then "5 usd for a book", then "5 eur for a book". Screenshot the cards and the Trackers tab, narrow and wide.
- [ ] **Step 4:** Update CLAUDE.md (Trackers paragraph: units, aliases, refusal, the join; Configuration: remove `TRACKER_CURRENCY` and `VITE_TRACKER_CURRENCY`) and fix the sentence about currency words added on 2026-12-21.
- [ ] **Step 5: Commit** `test(agent): follow-up and currency cases` and `docs: tracker units and answers`

## Known gaps left open

- A record cannot be changed from npr to usd by a correction that says only "it was dollars" (the amounts must be written again).
- Chains longer than 4 messages are cut, so the oldest answer is lost.
- Two days in one new message still fall back to the model's date.
