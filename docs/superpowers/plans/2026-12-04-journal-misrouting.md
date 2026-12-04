# Journal Misrouting Fix Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A question about someone else, such as "did sudan gurng got bitten by a dog", never gets "no journal entries".

**Architecture:** Keep the model router, and add a code check behind it: a new journal question must be about the user or their journal, otherwise it goes to web search.

**Tech Stack:** Python 3.12, LangGraph, pytest.

**Spec:** this document, "What we know".

## What we know (2026-12-04)
- The running containers hold commit `db1b4b0` ("only about the user's own life"). The newer,
  stricter router prompt is uncommitted and not deployed.
- The user's messages at 13:51-13:52 made no Tavily call, so they were not searched on the web.
- With the new prompt, the router alone chose `web` 3 of 3 times for the same question in a new
  chat, after a journal question, and after the wrong reply.
- Not known: that the deployed prompt misroutes it in the user's actual chat. Task 1 checks.
- A prompt can only make a misroute less likely. Nothing in code stops one today.
- Separate: one reply failed at 13:41 with Gemini 503 "high demand". Not part of this plan.

## Approach
- **A (chosen): code check after the router.** A `journal_question` step that is not a follow-up
  and whose message has no word about the user or journal becomes a `web` step.
- B: prompt only. Cheapest, no guarantee.
- C: ask "your journal or the web?". Never wrong, but an extra turn.

Cost of A: a journal question without such a word ("which cafés were visited last week?") would
go to web search, sending the router's search question to Tavily.

## Global Constraints
- Self words, whole words, any case: `i`, `me`, `my`, `mine`, `we`, `us`, `our`, `journal`,
  `log`, `logged`, `entry`, `entries`.
- A follow-up counts only if this chat has a stored journal question.
- The search question stays the router's instruction, under the existing web privacy rule.
- Tests first. No push.

## Review Focus
- "What did I get done this week?" and "which cafés have I liked?" stay in the journal.
- "tell me more about the second one" after a journal answer stays; with no earlier question it does not.
- "more" paging is unaffected.
- A web step already in the route: no second web search.
- Names containing a self word ("Meera", "Iceland") do not count.

---

### Task 1: Reproduce
- [ ] With the user's agreement (a few Gemini calls): run the router with the deployed prompt
  (`git show HEAD:backend/service/prompts/agents/router.txt`) and the new one on the question,
  5 times each. Record the routes here.

### Task 2: Ship the stricter prompt
- [ ] `DATABASE_KEY=test-key make test` passes.
- [ ] Commit `fix(agent): offer journal drafts only for the user's own experiences`.

### Task 3: Code check
**Files:** Modify `backend/service/gemini/agent/supervisor.py` (`router_node`); Test `tests/service/test_journal_question.py`.
**Produces:** `about_the_user(message: str) -> bool`.
- [ ] Failing tests: the Sudan Gurung question routed to the journal runs a web search and shows
  no journal reply; each Review Focus line; the journal reader is not called when rerouted.
- [ ] Run: FAIL. Implement the check before the route is returned. Run: PASS.
- [ ] Add one sentence to the journal paragraph in `CLAUDE.md`.
- [ ] Full tests pass. Commit `fix(agent): keep questions about others out of the journal`.

### Task 4: Deploy and verify
- [ ] With the user's agreement: `docker compose up --build -d`.
- [ ] The user hard-refreshes and asks the question in a new chat. Expected: a cited web answer,
  or the web search's "could not verify" reply.
