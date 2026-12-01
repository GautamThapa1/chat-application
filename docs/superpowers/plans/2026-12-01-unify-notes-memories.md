# Unify Notes and Memories Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Store notes and memories in one `items` table with a `kind` column, behind one shared code path, so the duplicate code in `memory_store.py` and the note functions in `db.py` goes away. The RPCs, HTTP API and model tools stay the same.

**Architecture:** This happens in two phases. **Phase A** (Tasks 1–3) moves every note and memory operation into a new module, `backend/service/text_items.py`, driven by an `ItemKind` config, while both old tables stay in place. The existing public functions (`db.save_note`, `memory_store.save_memory`, …) become one-line wrappers. **Phase B** (Tasks 4–6) points that module at one `items` table and one embedding index, job and dedupe table set, migrates existing rows in `init_db()`, and re-embeds everything into one Qdrant collection.

**Tech Stack:** Python 3.12, SQLite + SQLCipher, Qdrant, gRPC, pytest.

**Spec:** No separate spec. The design was agreed in conversation on 2026-12-01: "option 1 (shared code) then option 2 (one table with `kind`)". The design is summarized in Architecture above.

## Global Constraints

- `kind` values are exactly `'note'` and `'memory'`, enforced with `CHECK (kind IN ('note','memory'))`.
- Every items query filters by both `user_id` **and** `kind`. Raw SQL against `items` lives only in `text_items.py`.
- RPCs, proto messages, HTTP routes, `chatStore.js`, the model tool names, `WRITE_TOOLS` and the `🧠 Memory saved` status do not change. `make proto` must produce no diff.
- Idempotency operation names (`save_note`, `update_note`, `save_memory`, `update_memory`, …) do not change.
- Never call Qdrant while holding the SQLite write lock. Deletes go through `delete_vectors_after_commit` inside `@vector_deletes_after_commit()`.
- Clear-all with a confirmation phrase stays notes-only.
- The migration runs inside `init_db()`'s transaction, can safely run again (it does nothing once `notes` and `memories` are gone) and must handle a database where either table is missing.
- Commits use `type(scope): summary` and go straight to `main` (user preference). Do not push without asking.
- Before each commit: `DATABASE_KEY=test-key make test`. At the end, also run `cd frontend && npm test && npm run build`.

## Review Focus

1. **A note and a memory had the same ID before migration** (for example note 5 and memory 5). After migration both exist and belong to the right user and kind, and `delete_memory(new_id)` does not delete the note. → Task 4 test `test_migration_remaps_colliding_ids`.
2. **A memory query with no `kind` filter returns notes.** `search_memories("x")` must not return a note that contains "x". → Task 1 test `test_kinds_are_isolated[...]`, re-run in Task 5.
3. **A retried `save_memory` after migration** returns a stored response with the old memory ID. Memory idempotency records are deleted during migration, so a retry saves again and does not return an ID that points at nothing. → Task 4 test `test_migration_drops_memory_idempotency_records`.
4. **Qdrant is unavailable or empty right after the deploy.** Hybrid search falls back to keyword results for both kinds while re-embedding runs. → Task 6 test `test_hybrid_search_keyword_fallback_before_reindex[note|memory]`.
5. **Legacy `memory:`-titled notes** still become memories: `kind` flips to `'memory'` and the prefix is stripped. → Task 5 test `test_legacy_memory_titled_note_becomes_memory`.

---

## File Structure

| File | Responsibility |
|---|---|
| Create `backend/service/text_items.py` | `ItemKind` configs, plus all CRUD, keyword and hybrid search, embedding queue, reconcile, pending-jobs and upsert logic for both kinds |
| Create `backend/service/test_text_items.py` | Behavior tests that run against both kinds |
| Create `backend/service/test_items_migration.py` | Old-schema-to-`items` migration tests |
| Modify `backend/service/db.py` | Note functions become wrappers. The notes schema is replaced by an `items` schema and migration |
| Modify `backend/service/memory_store.py` | Shrinks to wrappers plus `init_memory_storage` (which becomes a no-op shim in Task 5) |
| Modify `backend/service/note_vector_index.py` | Adds the `"items"` entity, and `kind` in the payload and search filter |
| Modify `backend/service/embedding_worker.py` | One `"item"` job source replaces `note` + `memory` |
| Modify `compose.yaml`, `render.yaml`, `README.md`, `CLAUDE.md` | Collection-prefix setting changes, and documentation |
| Create `scripts/drop_legacy_item_collections.py` | Removes the old note and memory Qdrant collections, run by hand after verifying |

---

## Phase A — shared code, two tables

### Task 1: Behavior tests that run against both kinds

**Files:**
- Create: `backend/service/test_text_items.py`

**Interfaces:**
- Consumes: the current public APIs, `db.save_note_idempotent`, `db.update_note_idempotent`, `db.delete_note`, `db.search_notes`, `db.search_notes_hybrid`, `db.get_pending_note_embeddings`, `db.upsert_note_embedding`, `db.record_note_embedding_failure` and their `memory_store.*_memory*` counterparts. Use the existing fixtures from `backend/service/test_db.py` (temporary DB, `QDRANT_URL=:memory:`).
- Produces: a pytest fixture `kind_api` parametrized as `["note", "memory"]` that returns a small adapter object with methods `save(user_id, title, content, key) -> dict`, `update(...)`, `delete(user_id, id) -> bool`, `search(user_id, kw) -> list[dict]`, `hybrid(user_id, kw, vec, model) -> list[dict]`, `pending(limit) -> list[dict]`, `upsert(...)`, `fail(id, err)`. Later tasks change only the adapter, never the tests.

- [ ] **Step 1: Write the tests.** Each runs for both kinds:
  - `test_save_then_search_finds_item`: save "Paris trip" and search "paris" returns exactly that ID.
  - `test_update_changes_text_and_requeues_embedding`: after an update, `pending()` contains the ID again.
  - `test_delete_removes_item_and_blanks_idempotency_text`: after a delete, the stored `api_idempotency.response_json` for that ID has `title == "" and content == ""`.
  - `test_other_user_cannot_see_update_or_delete`: user 2's search returns nothing, and `delete(user2, id)` is `False`.
  - `test_kinds_are_isolated`: save a note "alpha" and a memory "alpha". Note search returns only the note and memory search only the memory.
  - `test_hybrid_rejects_stale_vector`: upsert a vector, update the content, and hybrid search with that vector ranks by keyword only (the similarity is dropped because the hash doesn't match).
  - `test_idempotent_save_replays`: the same key twice gives the same ID and one row.
  - `test_record_failure_backs_off`: after `fail()`, `pending()` immediately excludes the ID.
- [ ] **Step 2: Run** `DATABASE_KEY=test-key uv run pytest backend/service/test_text_items.py -v`. Expected: **PASS** (these are characterization tests). Any failure is an existing difference between notes and memories. Write it down in the commit message, then decide whether to fix it here or mark it `xfail` with a reason.
- [ ] **Step 3: Commit** `test(service): characterize note and memory behavior for both kinds`

### Task 2: `text_items.py` with `ItemKind`, notes routed through it

**Files:**
- Create: `backend/service/text_items.py`
- Modify: `backend/service/db.py` (note functions at about lines 250, 330, 1506–1730, 2263–2600)

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class ItemKind:
      name: str              # "note" | "memory"
      table: str             # "notes" | "memories"   (Phase B: "items")
      id_column: str         # "note_id" | "memory_id" (Phase B: "item_id")
      index_table: str; jobs_table: str; dedupe_table: str
      vector_entity: str     # "notes" | "memories"   (Phase B: "items")
      write_ops: tuple[str, ...]   # e.g. NOTE_WRITES
  NOTE: ItemKind; MEMORY: ItemKind
  ```
  Functions, all taking `kind: ItemKind` first: `queue_embedding(conn, kind, item_id, user_id, title, content, *, reset_attempts=True)`, `reconcile_jobs(conn, kind)`, `save_in_transaction(conn, kind, user_id, title, content) -> dict`, `save_idempotent(kind, user_id, title, content, key) -> dict`, `update_in_transaction(...) -> dict`, `update_idempotent(...)`, `delete(kind, user_id, item_id) -> bool` (decorated `@db.vector_deletes_after_commit()`), `list_items(kind, user_id, limit, offset) -> tuple[list[dict], int]`, `search(kind, user_id, keyword) -> list[dict]`, `search_hybrid(kind, user_id, keyword, query_embedding, model, limit=20) -> list[dict]`, `get_pending(kind, limit, lease_owner) -> list[dict]`, `record_failure(kind, item_id, error)`, `upsert_embedding(kind, ...)` (same signature as today's `upsert_note_embedding` after `kind`).
- Table and column names come only from `ItemKind` constants and are never user input, so building them into the SQL text is safe. Add a comment saying so.

- [ ] **Step 1: Change the `kind_api` adapter's note branch** to call `text_items.*(text_items.NOTE, ...)`. Run the Task 1 tests: they FAIL with `ModuleNotFoundError`.
- [ ] **Step 2: Implement `text_items.py`** by moving the note implementations out of `db.py` and swapping the literal names for `kind.*`. Notes-only logic (`clear_notes*`, `get_legacy_note_embedding`, the confirmation phrase) stays in `db.py`.
- [ ] **Step 3: Replace the bodies of the `db.py` note functions** with one-line wrappers, for example `def save_note(user_id, title, content): return text_items.save(text_items.NOTE, user_id, title, content)`. The import must not be circular: `text_items` imports `db` for `get_connection`, `InvalidInput` and `_forget_stored_text`, so `db` imports `text_items` lazily inside the wrappers.
- [ ] **Step 4: Run the full backend suite**, `DATABASE_KEY=test-key make test`. Expected: all PASS.
- [ ] **Step 5: Commit** `refactor(service): move note persistence into text_items`

### Task 3: Route memories through `text_items`

**Files:**
- Modify: `backend/service/memory_store.py`, `backend/service/test_text_items.py` (adapter)

**Interfaces:**
- Consumes: `text_items.MEMORY` and the functions from Task 2.
- Produces: `memory_store` public names keep their exact signatures (`chat_service.py`, `embedding_worker.py` and `gemini_chat.py` don't change) as one-line wrappers. `_migrate_legacy_memory_notes` and `init_memory_storage` stay for now.

- [ ] **Step 1: Point the adapter's memory branch at `text_items.*(text_items.MEMORY, ...)`.** Tests FAIL until `MEMORY` exists.
- [ ] **Step 2: Define `MEMORY` and replace the `memory_store` bodies with wrappers.** Delete the duplicate implementations.
- [ ] **Step 3: Run** `DATABASE_KEY=test-key make test`, and check `wc -l backend/service/memory_store.py`. Expected: all PASS, and the file is under about 150 lines.
- [ ] **Step 4: Commit** `refactor(service): share memory persistence with notes via text_items`

---

## Phase B — one table

> **Before deploying Phase B:** confirm `BACKUP_S3_BUCKET` is set on Render and that a recent backup exists. Phase B rewrites user data and cannot be rolled back without a backup.

### Task 4: `items` schema and migration from the old tables

**Files:**
- Create: `backend/service/test_items_migration.py`
- Modify: `backend/service/db.py` (`init_db`, about lines 580–640), `backend/service/memory_store.py` (`init_memory_storage`)

**Interfaces:**
- Produces this schema:
  ```sql
  items(id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        kind TEXT NOT NULL CHECK (kind IN ('note','memory')),
        title TEXT NOT NULL, content TEXT NOT NULL,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)
  INDEX idx_items_user_kind ON items(user_id, kind, id)
  item_embedding_index(item_id PK → items ON DELETE CASCADE, user_id, model, dimensions, collection, content_hash, updated_at)
  item_embedding_jobs(item_id PK → items ON DELETE CASCADE, user_id, attempts, next_attempt_at, last_error, lease_owner, lease_until)
  item_embedding_dedupe(item_id, content_hash, model, PK(all three), FK item_id → items ON DELETE CASCADE)
  ```
  (The columns match today's note tables, with `note_id` renamed to `item_id`.)
- Produces `_migrate_to_items(conn) -> None`, called from `init_db()` after the `items` tables are created. In order:
  1. If `notes` exists: `INSERT INTO items (id, user_id, kind, title, content, created_at) SELECT id, user_id, 'note', … FROM notes`. **Note IDs are kept**, so note idempotency records and any client-held note IDs stay valid.
  2. If `memories` exists: insert each memory **without** an ID, so it gets a new one. Keep no mapping.
  3. `DELETE FROM api_idempotency WHERE operation IN ('save_memory','update_memory','delete_memory')`.
  4. `DELETE FROM agent_checkpoints` and `agent_checkpoint_writes` (they quote old IDs and are rebuilt from messages).
  5. Drop `note_embedding_index/jobs/dedupe`, `memory_embedding_index/jobs/dedupe`, `memories` and `notes`. Keep `note_embeddings_legacy` only if the worker still reads it, otherwise drop it too. Check `get_legacy_note_embedding` callers first.
  6. Do **not** copy embedding index rows. Reconcile in Task 5 queues every item for re-embedding.
- Old Qdrant points are not deleted here (no Qdrant calls under the write lock). Task 6's script handles them.

- [ ] **Step 1: Write the failing tests** in `test_items_migration.py`. Each builds an old-schema database by running the pre-Phase-B DDL from a fixture copied verbatim from `db.py` and `memory_store.py` at the commit Task 3 left:
  - `test_migration_keeps_note_ids`: note 7 becomes `items` id 7 with kind 'note'.
  - `test_migration_remaps_colliding_ids`: note 5 and memory 5 for the same user give 2 rows, distinct IDs, the right kinds and the same text.
  - `test_migration_drops_memory_idempotency_records`: `save_memory` rows are gone and `save_note` rows remain.
  - `test_migration_queues_all_items_for_embedding`: after `init_db()`, `item_embedding_jobs` has one row per item.
  - `test_migration_is_idempotent`: running `init_db()` twice keeps the same row count.
  - `test_migration_with_only_notes_table` and `test_fresh_database_has_no_legacy_tables`.
- [ ] **Step 2: Run** `DATABASE_KEY=test-key uv run pytest backend/service/test_items_migration.py -v`. Expected: FAIL (no `items` table).
- [ ] **Step 3: Implement the schema and `_migrate_to_items`.** `init_memory_storage` stops creating the memory tables (it keeps only the legacy-title conversion, moved in Task 5).
- [ ] **Step 4: Run the migration tests.** Expected: PASS. The full suite is still expected to fail until Task 5. Don't commit yet; Tasks 4 and 5 are one commit.

### Task 5: Point `ItemKind` at `items`

**Files:**
- Modify: `backend/service/text_items.py`, `backend/service/memory_store.py`, `backend/service/db.py`, `backend/service/embedding_worker.py`

**Interfaces:**
- `ItemKind` loses `table`, `id_column`, `index_table`, `jobs_table`, `dedupe_table` and `vector_entity`. Every query uses `items` / `item_*` tables with `AND kind = ?` (`kind.name`). Joins with the index, jobs and dedupe tables join through `items` and filter on `kind`.
- `reconcile_jobs(conn)` and `get_pending(limit, lease_owner)` take **no** kind. One job queue covers both kinds, and each returned row includes `kind`.
- `embedding_worker.py`: replace the `"note"` and `"memory"` job sources with one `"item"` source using `text_items.get_pending`, `text_items.upsert_embedding` and `text_items.record_failure`. The `memory_store` and `db` wrappers for pending, upsert and failure stay only if `chat_service` RPCs (`UpsertNoteEmbedding`, `UpsertMemoryEmbedding`) still call them. They should then check that the item's `kind` matches the RPC and return `NOT_FOUND` otherwise.
- Legacy conversion moves to `text_items.convert_legacy_memory_titles(conn)`: `UPDATE items SET kind='memory', title=<stripped or 'Memory'> WHERE kind='note' AND lower(trim(title)) LIKE 'memory:%'`, then requeue the converted rows. Delete `_migrate_legacy_memory_notes`.

- [ ] **Step 1: Add the test** `test_legacy_memory_titled_note_becomes_memory` to `test_text_items.py`: insert the note "Memory: likes tea", run `init_db()`, and expect one memory titled "likes tea" and zero notes.
- [ ] **Step 2: Implement the Interfaces changes above.**
- [ ] **Step 3: Run** `DATABASE_KEY=test-key make test`. Expected: all PASS, including the unchanged Task 1 tests (`test_kinds_are_isolated` now checks the `kind` filter).
- [ ] **Step 4: Commit** `feat(service): store notes and memories in one items table`

### Task 6: One Qdrant collection, settings and docs

**Files:**
- Modify: `backend/service/note_vector_index.py`, `backend/service/text_items.py`, `compose.yaml`, `render.yaml`, `README.md`, `CLAUDE.md`
- Create: `scripts/drop_legacy_item_collections.py`
- Test: `backend/service/test_vector_writes.py`, `backend/service/test_text_items.py`

**Interfaces:**
- `collection_name(model, dimensions, entity)` accepts `"items"` with the prefix `QDRANT_ITEM_COLLECTION_PREFIX`, defaulting to `f"{QDRANT_COLLECTION_PREFIX or 'note_embeddings'}_items"`, and raises if it equals the conversations prefix. Remove the `"notes"` / `"memories"` entities. `QDRANT_MEMORY_COLLECTION_PREFIX` is no longer read, but keep the conversations default derived exactly as today so the conversation collection name does not change.
- `upsert(...)` stores the payload `{"user_id", "kind"}`. `search(user_id, vector, model, limit, kind)` filters on both fields.
- The script lists collections whose names start with the old note prefix or the memory prefix, but **not** the items or conversations prefixes. It prints them and deletes them only with `--yes`.

- [ ] **Step 1: Write the failing tests:**
  - `test_vector_search_filters_by_kind` in `test_vector_writes.py`: upsert note and memory points with the same vector, and search with `kind="memory"` returns only the memory ID.
  - `test_conversation_collection_name_unchanged`: same env, same name as before.
  - `test_hybrid_search_keyword_fallback_before_reindex[note|memory]` in `test_text_items.py`: with no vectors indexed, hybrid search still returns the keyword match.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement the Interfaces changes above**, and update `compose.yaml`, `render.yaml`, README and CLAUDE.md. In CLAUDE.md: the `memory_store.py` description, the Configuration list, and a "Phase B re-embeds all items once" note under Deployment.
- [ ] **Step 4: Run the full check:** `DATABASE_KEY=test-key make test`, `make proto && git diff --exit-code backend/generated/`, `cd frontend && npm test && npm run build`. Expected: all pass and the proto diff is empty.
- [ ] **Step 5: Commit** `feat(service): index notes and memories in one Qdrant collection`

### After deploy (manual, ask the user first)

- [ ] Confirm the S3 backup exists before pushing.
- [ ] After the deploy, watch `docker compose logs -f service` (or the Render logs) until the embedding worker has drained `item_embedding_jobs`.
- [ ] Check that search works for one note and one memory in the live app.
- [ ] Run `uv run python scripts/drop_legacy_item_collections.py`, check the list, then rerun it with `--yes`.
