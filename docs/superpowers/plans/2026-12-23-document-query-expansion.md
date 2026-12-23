# Document Query Expansion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A question worded differently from the document still finds the right passage, with no extra Gemini chat call.

**Architecture:** The documents specialist already writes the search query. It also writes up to two other wordings in the same tool call (`also`). The RAG service searches each one by meaning and by keywords and merges all the rankings with the `merge` (reciprocal rank fusion) it has.

**Tech Stack:** gRPC, Qdrant or stored vectors, Gemini embeddings.

**Spec:** the user's request of 2026-12-23 ("is there query expansion, if not write a plan"); no separate spec.

> **Stopped after Task 1 (2026-12-23): the gate was not met.** Hard questions: 100% in the top 5 with and
> without other wordings. Easy: 100% both ways. Unanswerable questions that found something: 57% → 79%.
> Tasks 2 to 4 are not to be built unless a new measurement on a larger library shows misses.

## Where it stands

| Search | Expansion today | In this plan |
|---|---|---|
| Web | yes: the router writes up to 3 queries, and a second round searches again | no change |
| Documents | no: one query, and the prompt says to try once more after a miss (one more Gemini call) | **yes** |
| Notes, memories | no | no: there is no relevance cut-off, so close items are already returned |
| News, journal | no | no: small sets, same reason |

Measured 2026-12-22 on 26 easy questions, with no cut-offs: meaning alone put the right passage in the top 5 for 100%, keywords alone for 62%. At about the shipped cut-offs both together reach 100%. So that set cannot show a gain: Task 1 measures harder questions first and **may end the plan**.

## Global Constraints

- No extra chat call. At most 2 extra embeddings per search, sent with the question in one request.
- The user's question always counts: variants only add rankings, and the original's two rankings weigh double.
- Any failure of a variant falls back to today's search; never an error for the user.
- `DOCUMENT_MAX_VARIANTS` (RAG service, default 2, `0` = off) is the off switch, no deploy of code needed.
- Every hit is still read from `rag.db` for its owner and status. Never log a query or a variant: only counts.
- Commit to `main`, do not push. Ask before each live run.

## Review Focus

1. Variants that repeat the question, are blank or too long: dropped, not refused (Task 2).
2. A variant drifting off the subject must not push out the right passage (Tasks 1, 2).
3. Unanswerable questions must not find more than before (Tasks 1, 4).
4. Embeddings or Qdrant down: keywords only, with all wordings (Task 2).
5. The admin page's count of question embeddings stays true: it counts every embedding (Task 2).

---

### Task 1: Measure, and decide whether to go on

**Files:** `scripts/document_cases.json`, `scripts/evaluate_documents.py`, its tests.

- [ ] Add 20 `hard` questions over the existing made-up documents: 6 in everyday words the document does not use, 5 vague ones, 5 that ask two things, 4 in Nepali or romanised Nepali. Each has the `quote` that answers it (two for the two-part ones) and two hand-written `also` wordings.
- [ ] `run` saves scores for the question and each wording; `report` prints top-1 and top-5 for hard questions, with and without `also`, at the shipped cut-offs, and the unanswerable rate (add `also` to those 14 too).
- [ ] Offline tests with a fake embedder; commit.
- [ ] **Ask, then run live** (about 175 embeddings, no chat calls).
- [ ] **Gate:** go on only if top 5 on hard questions rises by 10 points or more, easy questions lose nothing, and unanswerable finds rise by 5 points or less. Otherwise record the numbers in CLAUDE.md and stop.

### Task 2: Search with several wordings in the RAG service

**Files:** `backend/proto/rag.proto` (`repeated string also = 4` in `SearchDocumentsRequest`), `backend/rag/search.py`, `server.py`, `main.py`, `limits.py` (`max_variants()`), `documents.py` (`count_question(user_id, day, n=1)`), `backend/llm/embeddings.py` (`embed_texts(client, texts, *, task_type) -> list[list[float]]`, one request). Tests: `tests/rag/`.

**Produces:** `search.search(user_id, query, document_id, limit, index, embed_many, on_index_error=None, also=())`; `merge(*rankings, weights=None)`.

- [ ] Failing tests: a passage only a variant finds is returned; the original's best hit stays first when a variant disagrees; blank, repeated (ignoring case and spaces), over-long and extra variants are dropped; `DOCUMENT_MAX_VARIANTS=0` equals today's result; embedding failure uses keywords for all wordings; three embeddings count as three; another user's passage never appears through a variant.
- [ ] Implement, `make proto`, run `tests/rag`, commit `feat(rag): search documents with several wordings`.

### Task 3: Let the specialist write the wordings

**Files:** `backend/llm/document_tools.py` (declaration, `FIELDS`, `validate`), `backend/llm/ports.py`, `backend/orchestrator/rag_client.py`, `scripts/eval_documents_port.py`, `backend/llm/prompts/agents/documents.txt`. Tests: the documents tool tests.

- [ ] `also`: optional list of up to 2 strings, "The same question in other words the document might use, such as its formal term. Same subject; never a new question." A bad `also` is dropped and the search still runs.
- [ ] Prompt: send `also` with every search, in the document's language if it differs from the user's; keep names, numbers and codes exactly. Replace "If the first search misses, try once more" with "Search again only for a part still unanswered". Update one example.
- [ ] Failing tests first: `also` reaches the port cleaned; a call without it works; no query or variant reaches a log line (add to the marker test). Commit `feat(documents): search with other wordings of a question`.

### Task 4: Check and switch on

- [ ] Add 4 agent cases (other wording, vague, two-part, not in the document). All backend tests, `make evals`, frontend tests and build.
- [ ] Document `DOCUMENT_MAX_VARIANTS` in `compose.yaml`, `render.yaml`, README and CLAUDE.md.
- [ ] **Ask, then run live:** the 4 new cases and the documents ones, once each (about 25 chat calls). Targets: right passage cited in at least 90%, no invented answer, search time up by 0.5 s or less.
- [ ] Rebuild Docker; ask one question in the browser and open its source. To undo at any time: `DOCUMENT_MAX_VARIANTS=0`.
