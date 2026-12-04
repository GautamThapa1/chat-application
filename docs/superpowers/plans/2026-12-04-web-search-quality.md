# Web Search Quality Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** More web questions get a correct, cited answer, without weakening the protection against untrusted pages.

**Architecture:** The pipeline stays: router, one Tavily search, one reading call with no tools or history, code-built reply. Changes: the reader points at passages code made instead of copying quotes; code picks better sources and the user's date; weather data is rendered as sentences; a failed answer gets one second search.

**Tech Stack:** Python 3.12, httpx, google-genai, pytest, `scripts/evaluate_web_search.py`.

**Spec:** this document, "Where it stands".

## Where it stands
Last run `20261203-111620-051819-fix-1-2-3` (33 questions; graded mostly by Claude, so treat as indicative):
- Useful answers: 18 of 30 (7 partly, 5 not).
- Sentences shown: 18 of 23 fully supported, 5 partly.
- Sentences dropped: 12 of 39, of which 11 were fully or partly supported. Re-running the check on them:
  4 had a quote not copied exactly; 7 had a name or number outside the quote (a publication
  date, a place, a range such as ages "18 to 64").
- Weather (reproduced 2026-12-04): the page is raw JSON; both correct sentences were dropped.
- Weak sources seen: a January article for "latest", a Facebook post, indirect headlines.
- `today` and the time range use the UTC date, not the user's.

## Global Constraints
- The reading call keeps no tools and no history; page text stays out of graph state, history and logs.
- Only URLs returned by the search are linked. Injection cases stay 0, private leaks stay 0.
- No change may lower the share of shown sentences that are fully supported (18 of 23).
- At most 2 searches per question, and each one counts against the search limits.
- Tests first. Commit per task. No push.

## Targets
Useful answers at least 23 of 30; wrongly dropped sentences at most 4; weather questions answered.

## Review Focus
- A passage ID that does not exist, or belongs to another result: the sentence is dropped.
- A page with no sentence breaks (JSON, tables, one huge line): passages stay bounded.
- A publication date that is missing or unreadable: it supports nothing.
- Filtering leaves no results: keep the unfiltered ones.
- Second search refused by the limit or failing: the first outcome is returned.

---

### Task 1: Measure first
**Files:** Modify `scripts/web_search_questions.json`; Test `tests/test_evaluate_web_search.py`.
- [ ] Add 6 questions: weather in Kathmandu and in London; Nepal news today; an exchange rate; a sports result; a local event this week. Give each `should_search: true`.
- [ ] With the user's agreement (live quota): run with `--label before`; grade; `report`. This is the baseline.
- [ ] Commit `test(eval): add everyday web questions`.

### Task 2: Cite passages instead of copying quotes
**Files:** Modify `web_search.py`, `gemini/agent/web.py`, `prompts/agents/web.txt`; Test `tests/service/test_web_search.py`, `test_web_agent.py`.
**Produces:** `passages(result: Result) -> list[str]` (sentences or lines, each at most 300 characters, in page order). The reader gets `results[].passages: [{"p": int, "text": str}]` and returns claims `{text, source, passages: [int]}` (1 or 2, adjacent). The quote passed to `_supported` is the text code looks up.
- [ ] Failing tests: split on sentences and lines; long lines are cut; unknown or non-adjacent IDs drop the claim; a number outside the chosen passages is still dropped; injection tests unchanged.
- [ ] Implement; tell the reader to include the passage holding every name and number.
- [ ] Tests pass. Commit `fix(web): let the reader cite passages`.

### Task 3: Dates and ranges
**Files:** Modify `web_search.py`, `web.py`; Test as above.
- [ ] Failing tests: month, day and year of the cited result's publication date count as known; "18 to 64" is supported by "18–64" and "18-64"; another date or number is still dropped.
- [ ] Failing tests: `today` in the reader input and `time_range_for` use the user's timezone (23:00 UTC in Kathmandu is the next day).
- [ ] Implement. Commit `fix(web): accept publication dates and ranges, use the user's day`.

### Task 4: Weather data pages
**Files:** Create `backend/service/web_weather.py`; Modify `web_search._results`.
**Produces:** `readable(content: str) -> str`: for JSON with `location.name` and `current`, sentences such as "The temperature in Kathmandu is 17.9 degrees Celsius." with the local observation time; otherwise unchanged.
- [ ] Failing tests: the captured Kathmandu page; missing or wrong-type fields skipped; strings over 60 characters and links not copied; parsed before `MAX_RESULT_CHARS` cuts; other content unchanged; a wrong temperature is dropped.
- [ ] Implement. Commit `fix(web): read weather data pages as sentences`.

### Task 5: Better sources
**Files:** Modify `web_search.py`; Test `test_web_search.py`.
- [ ] Failing tests: for recent questions, results dated outside twice the time range are dropped when others remain; social sites (`facebook.com`, `x.com`, `instagram.com`, `tiktok.com`, `reddit.com`) are dropped when others remain; trusted sites are listed first.
- [ ] Implement. Commit `fix(web): prefer recent and direct sources`.

### Task 6: Second try and a clearer failure
**Files:** Modify `web_search.py`, `web.py`; Test `test_web_agent.py`.
- [ ] Failing tests: when no sentence survives, search once more without the time range and domain preference, if the limit allows; never a third; a refused or failed retry keeps the first outcome; the final message says what was searched for and lists the closest pages with titles (escaped, no other links).
- [ ] Implement. Commit `fix(web): retry once and explain a failed search`.

### Task 7: Compare and document
- [ ] `DATABASE_KEY=test-key make test`.
- [ ] With the user's agreement: run `--label after`, grade, `report`, `history`; compare with Task 1. If a target is missed or support drops, report it before going further.
- [ ] Update `CLAUDE.md` and `README.md`. Commit `docs: describe web search changes`.

## Later, only if the numbers ask for it
- A second model call that checks each shown sentence against its passage (for the 5 partly
  supported ones). It adds a call per question.
- `search_depth: advanced` in Tavily, which costs more credits.
- A dedicated weather or exchange-rate tool.
- Adding Nepali outlets to the trusted list: the user should choose which ones.
