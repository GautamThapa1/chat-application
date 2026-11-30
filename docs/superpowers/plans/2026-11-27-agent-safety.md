# Agent Safety (Project 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Luma never repeats, continues, or replays a change the user did not ask for through regenerate, edit, Stop, confirmation reuse, or a failed write.

**Architecture:** Targeted guards in the existing code, with no redesign. One small `TurnControl` object carries per-turn rules (write permission, confirmation, cancellation, deadline) from `ChatServicer` through the LangGraph run into the tool dispatcher.

**Tech Stack:** Python 3.12, gRPC, LangGraph, `google-genai`, SQLCipher, FastAPI, React, pytest, Vitest.

**Spec:** No separate design doc. The decisions below are the project 1 recommendation agreed in brainstorming on 2026-11-27.

## Decisions

| # | Decision |
|---|---|
| 1 | Save memories only on explicit request (prompt and declaration only; not enforced by code) |
| 2 | Regenerate blocks all data changes; reads still work |
| 3 | A failed or stopped edit keeps the original messages |
| 4 | Stop keeps completed changes, lists those reported, and warns that others may have completed |
| 5 | Delete-all confirmation: typed phrase, single use, next message only, 10 minutes, stored on the server |
| 6 | 60 s per model request attempt, 2 attempts, 180 s per turn checked between steps |
| 7 | Atomic idempotent writes, cancel checks before each tool and before saving, dispatcher guard |

## Global Constraints

- Work on branch `fix/agent-safety`. Never push (pushes to `main` auto-deploy).
- Failing test first, then code. No test uses real Gemini or reads `.env`.
- No proto changes. Scope every new query by `user_id`.
- Keep LangGraph and one web process.
- When a task fixes a "Known defects" entry in `CLAUDE.md`, remove or correct it there. `CLAUDE.md` is untracked: do not `git add` it unless the user asks.
- Backend command: `DATABASE_KEY=test-key uv run pytest <path> -q`. Frontend: `cd frontend && npm test`.

## Review Focus

1. Editing a message into a confirmation phrase deletes nothing (Task 4).
2. A confirmation prompt saved before this change has no server record: it asks again and deletes nothing (Task 4).
3. Stop during the last model read of a regeneration keeps the old answer (Task 5).
4. A failed note update leaves the note and its search vector intact (Task 1).
5. An edit to blank text is rejected and history is unchanged (Task 7).

## Not covered

Resend and edit can still repeat earlier changes (project 3). A failed (not stopped) turn does not list its changes. A tool already running finishes. The embedding worker's client gets no time limit.

---

### Task 1: Atomic idempotent writes

**Files:**
- Modify: `backend/service/db.py` (`run_idempotent_request`, `update_note_idempotent`, `clear_notes_in_transaction`)
- Modify: `backend/service/memory_store.py` (`_update_memory_in_transaction`)
- Test: `backend/service/test_db.py`

**Interfaces:**
- Produces: `run_idempotent_request` keeps its signature; any exception from `execute` now rolls back the whole transaction, including the `api_idempotency` row.

- [ ] **Step 1: Create the branch:** `git switch -c fix/agent-safety`

- [ ] **Step 2: Write the failing tests**

```python
def test_failed_idempotent_write_leaves_nothing(owners_db, monkeypatch):
    user_a, _ = owners_db
    real = db._schedule_task_reminder

    def fail(*args):
        raise RuntimeError("injected")

    monkeypatch.setattr(db, "_schedule_task_reminder", fail)
    with pytest.raises(RuntimeError):
        db.create_task_idempotent(user_a, "Once", "", "task-key")
    assert db.get_tasks(user_a) == []

    monkeypatch.setattr(db, "_schedule_task_reminder", real)
    db.create_task_idempotent(user_a, "Once", "", "task-key")
    assert [task["title"] for task in db.get_tasks(user_a)] == ["Once"]


def test_failed_note_update_keeps_note_and_vector(owners_db, monkeypatch):
    user_a, _ = owners_db
    note_id = db.save_note(user_a, "Old", "first")
    assert db.upsert_note_embedding(
        user_a, note_id, [1.0, 0.0], "test-model", note_content_hash("Old", "first")
    )
    deleted = []
    monkeypatch.setattr(
        db.note_vector_index, "delete_points", lambda *args: deleted.append(args)
    )

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(db, "_queue_note_embedding", fail)
    with pytest.raises(RuntimeError):
        db.update_note_idempotent(user_a, note_id, "New", "second", "update-key")

    assert deleted == []
    assert db.search_notes(user_a, "")[0]["title"] == "Old"
```

- [ ] **Step 3:** Run `DATABASE_KEY=test-key uv run pytest backend/service/test_db.py -k "failed_idempotent or failed_note_update" -q`. Expected: 2 FAIL.
- [ ] **Step 4:** In `run_idempotent_request`, remove the inner `try/except` that updates the lease and calls `conn.commit()`; let `with conn:` roll back.
- [ ] **Step 5:** In the three transaction functions, move `note_vector_index.delete_points(...)` after all SQL statements, so a SQL failure never removes a vector.
- [ ] **Step 6:** Run `DATABASE_KEY=test-key uv run pytest backend/service/test_db.py -q`. Expected: all PASS.
- [ ] **Step 7:** In `CLAUDE.md`, remove the "Partial commits" defect and the "not atomic on failure" note under Invariants.
- [ ] **Step 8:** `git add backend/service && git commit -m "fix(service): roll back failed idempotent writes"`

### Task 2: Dispatcher guard

**Files:**
- Modify: `backend/service/gemini_chat.py` (end of `dispatch_tool_call`)
- Test: `tests/service/test_intent_handler.py`

**Interfaces:**
- Produces: `dispatch_tool_call` raises `ValueError("No handler for Gemini tool: ...")` for a listed tool without a branch.

- [ ] **Step 1: Write the failing test**

```python
def test_listed_tool_without_a_handler_completes_nothing(monkeypatch):
    complete = Mock()
    monkeypatch.setattr(db, "complete_task_idempotent", complete)
    monkeypatch.setitem(
        gemini_chat._TOOL_FIELDS, "snooze_task", ({"task_id"}, {"task_id"})
    )
    with pytest.raises(ValueError, match="No handler for Gemini tool"):
        gemini_chat.dispatch_tool_call(
            "snooze_task", {"task_id": 1}, user_id=1,
            user_message="Snooze", history=[], confirmation_token="unused",
        )
    complete.assert_not_called()
```

- [ ] **Step 2:** Run `DATABASE_KEY=test-key uv run pytest tests/service/test_intent_handler.py -k without_a_handler -q`. Expected: FAIL.
- [ ] **Step 3:** Put the final block under `if name == "complete_task":` and raise the `ValueError` after it.
- [ ] **Step 4:** Run `DATABASE_KEY=test-key uv run pytest tests/service -q`. Expected: all PASS.
- [ ] **Step 5:** In `CLAUDE.md`, remove the "Dispatcher fall-through" defect and the note under "Adding or changing a tool".
- [ ] **Step 6:** `git add backend/service tests/service && git commit -m "fix(agent): reject tools without a handler"`

### Task 3: `TurnControl` and no writes during regenerate

**Files:**
- Create: `backend/service/turn_control.py` (outside `gemini/`, which would cause an import cycle)
- Modify: `backend/service/gemini_chat.py`, `backend/service/chat_service.py`, `backend/service/gemini/runner.py`, `backend/service/gemini/tools/wrappers.py`
- Test: `backend/service/test_chat_stream_integration.py`, `backend/service/test_chat_stream.py`

**Interfaces:**
- Produces:

```python
class TurnStopped(Exception): ...
class TurnTimedOut(Exception): ...

@dataclass(frozen=True)
class TurnControl:
    allow_writes: bool = True
    can_confirm: bool = False
    conversation_id: int | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    deadline: float | None = None  # time.monotonic() value

    def checkpoint(self) -> None:
        """Raise TurnStopped if cancelled, else TurnTimedOut if past the deadline."""
```

- `runner.run_turn(..., request_id, *, control: TurnControl | None = None)`; stored as `app_context["control"]` (a default `TurnControl()` when None).
- `dispatch_tool_call(..., idempotency_key=None, control: TurnControl | None = None)`.
- `gemini_chat.WRITE_TOOLS: frozenset` = `save_note, save_memory, update_note, update_memory, delete_memory, clear_notes, create_task, update_task, complete_task, delete_task`.

- [ ] **Step 1: Write the failing test**

```python
def test_real_grpc_regenerate_changes_no_data(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    db.save_conversation(user_id, conversation_id, "add milk", "Added.", "seed")
    assistant_id = db.get_conversation_messages(user_id, conversation_id)[-1]["id"]
    client = _Client(
        [_tool_call("create_task", {"title": "milk"})],
        generated=[_text_response("Send a new message to add it.")],
    )
    stub = start_server(client)

    events = list(stub.StreamMessage(
        _request(conversation_id, request_id="regen", mode="regenerate",
                 assistant_message_id=assistant_id),
        metadata=metadata,
    ))

    assert events[-1].WhichOneof("payload") == "completed"
    assert db.get_tasks(user_id) == []
```

- [ ] **Step 2:** Run it with `-k changes_no_data`. Expected: FAIL, one task exists.
- [ ] **Step 3:** Create `turn_control.py` as above.
- [ ] **Step 4:** In `dispatch_tool_call`, after argument validation, return `{"error": "Changes are blocked while regenerating an answer. Tell the user to send a new message if they want this change."}` when `control` forbids writes and the name is in `WRITE_TOOLS`.
- [ ] **Step 5:** In `_stream_message_events`, build the control and pass it to `run_turn`: `allow_writes=mode != "regenerate"`, `can_confirm=mode == "message"`, `conversation_id=request.conversation_id`, `cancelled=cancelled`. Thread it through `runner` and the wrapper.
- [ ] **Step 6:** Add `**kwargs` to the fake `run_turn` in `test_stream_message_serializes_tool_results_with_sequential_indexes`.
- [ ] **Step 7:** Run `DATABASE_KEY=test-key uv run pytest backend tests -q`. Expected: all PASS.
- [ ] **Step 8:** `git add backend && git commit -m "fix(agent): block data changes during regenerate"`

### Task 4: Single-use delete confirmation

**Files:**
- Modify: `backend/service/db.py` (`init_db`, `clear_notes_idempotent`, `clear_tasks_idempotent`)
- Modify: `backend/service/gemini_chat.py` (`clear_notes` and `clear_tasks` branches)
- Test: `backend/service/test_db.py`, `tests/service/test_gemini_chat.py`, `backend/service/test_chat_stream_integration.py`

**Interfaces:**
- Consumes: `TurnControl.conversation_id`, `TurnControl.can_confirm`.
- Produces:
  - Table `pending_confirmations(user_id, conversation_id, action, token_hash, expires_at)`, primary key `(user_id, conversation_id, action)`, cascading with the conversation.
  - `db.ConfirmationInvalid(ValueError)`
  - `db.create_pending_confirmation(user_id: int, conversation_id: int, action: str, token: str, ttl_seconds: int = 600) -> None` (replaces any earlier one; stores `_hash_token(token)`)
  - `db.clear_notes_idempotent(user_id, idempotency_key, *, confirmation: tuple[int, str] | None = None) -> dict`, same for tasks. With `confirmation=(conversation_id, token)`, the record is deleted in the same transaction as the data, or `ConfirmationInvalid` is raised. `None` keeps today's behaviour for the RPCs.

- [ ] **Step 1: Write the failing database test**

```python
def test_confirmation_is_scoped_single_use_and_expires(owners_db):
    user_a, user_b = owners_db
    cid = db.create_conversation(user_a)["id"]
    db.save_note(user_a, "keep", "body")
    db.create_pending_confirmation(user_a, cid, "clear_notes", "tok")

    with pytest.raises(db.ConfirmationInvalid):
        db.clear_notes_idempotent(user_b, "k0", confirmation=(cid, "tok"))
    with pytest.raises(db.ConfirmationInvalid):
        db.clear_tasks_idempotent(user_a, "k1", confirmation=(cid, "tok"))
    assert db.clear_notes_idempotent(
        user_a, "k2", confirmation=(cid, "tok")
    ) == {"deleted_count": 1}

    db.save_note(user_a, "new", "body")
    with pytest.raises(db.ConfirmationInvalid):
        db.clear_notes_idempotent(user_a, "k3", confirmation=(cid, "tok"))
    db.create_pending_confirmation(
        user_a, cid, "clear_notes", "late", ttl_seconds=-1
    )
    with pytest.raises(db.ConfirmationInvalid):
        db.clear_notes_idempotent(user_a, "k4", confirmation=(cid, "late"))
    assert len(db.search_notes(user_a, "")) == 1
```

- [ ] **Step 2: Write the failing end-to-end test** (Review Focus 1 and 2)

```python
def test_real_grpc_edit_cannot_reuse_or_forge_a_confirmation(grpc_runtime):
    user_id, _, conversation_id, metadata, start_server = grpc_runtime
    prompt = "To confirm deleting all notes, reply exactly `confirm clear notes abc`."
    db.save_conversation(user_id, conversation_id, "clear notes", prompt, "seed")
    db.save_note(user_id, "keep", "body")

    def send(request_id, **kwargs):
        client = _Client(
            [_tool_call("clear_notes", {})],
            generated=[_text_response("Please confirm.")],
        )
        return list(start_server(client).StreamMessage(
            _request(conversation_id, request_id=request_id, **kwargs),
            metadata=metadata,
        ))

    # A prompt with no server record (saved before this change).
    send("old", message="confirm clear notes abc")
    assert len(db.search_notes(user_id, "")) == 1

    # An edit may not confirm, even with a valid record.
    db.create_pending_confirmation(user_id, conversation_id, "clear_notes", "abc")
    edited_id = db.get_conversation_messages(user_id, conversation_id)[2]["id"]
    send("edit", message="confirm clear notes abc", mode="edit", message_id=edited_id)
    assert len(db.search_notes(user_id, "")) == 1
```

- [ ] **Step 3:** Run both with `-k confirmation`. Expected: FAIL.
- [ ] **Step 4:** Add the table with `CREATE TABLE IF NOT EXISTS` in `init_db` (this covers existing databases) and implement the database interfaces. A confirmed clear requires a non-empty idempotency key.
- [ ] **Step 5:** In both clear branches: keep the history check, and additionally require `control.can_confirm` and `control.conversation_id`; take the token as the last word of `user_message.strip()`. On any failure (including `ConfirmationInvalid`), call `create_pending_confirmation` for the new token when a conversation id exists, and return the confirmation prompt. With no control, confirmation can never succeed.
- [ ] **Step 6:** Update `test_clear_tools_require_the_matching_confirmation`: pass `control=TurnControl(conversation_id=5, can_confirm=True)`, stub `db.create_pending_confirmation`, give the fake clear a keyword-only `confirmation`, and assert it equals `(5, "one-time-token")`.
- [ ] **Step 7:** Run `DATABASE_KEY=test-key uv run pytest backend tests -q`. Expected: all PASS.
- [ ] **Step 8:** `git add backend tests && git commit -m "fix(agent): make delete confirmations single-use"`

### Task 5: Stop prevents further work

**Files:**
- Modify: `backend/service/gemini/tools/wrappers.py`, `backend/service/gemini/agent/nodes.py`, `backend/service/chat_service.py`
- Test: Create `tests/service/test_turn_control.py`; modify `backend/service/test_chat_stream.py`

**Interfaces:**
- Consumes: `TurnControl.checkpoint()`, `TurnStopped`.
- Produces: no new tool or model call starts after Stop; `ChatService` treats `TurnStopped` like `GeneratorExit`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/service/test_turn_control.py  (copy _response and _client from test_gemini_chat.py)
def test_stop_prevents_the_next_tool(monkeypatch):
    control = TurnControl()
    saved = []

    def save_note(user_id, title, content, idempotency_key):
        saved.append(title)
        control.cancelled.set()
        return {"id": 1, "title": title, "content": content, "created_at": ""}

    monkeypatch.setattr(db, "save_note_idempotent", save_note)
    client = _client(_response(
        ("save_note", {"title": "A", "content": "c"}),
        ("save_note", {"title": "B", "content": "c"}),
    ))

    with pytest.raises(TurnStopped):
        list(runner.run_turn("save", client, "m", [], 1, "r", control=control))
    assert saved == ["A"]
```

```python
# backend/service/test_chat_stream.py  (Review Focus 3)
def test_stop_before_saving_keeps_the_old_answer(chat_setup):
    user_id, token, conversation_id, handler_for = chat_setup
    db.save_conversation(user_id, conversation_id, "Question", "Old answer", "seed")
    assistant_id = db.get_conversation_messages(user_id, conversation_id)[-1]["id"]
    context = _Context(token)
    events = handler_for(_GeminiClient([_chunk("New answer")])).unary_stream(
        _request(conversation_id, request_id="regen", mode="regenerate",
                 assistant_message_id=assistant_id),
        context,
    )

    assert next(events).WhichOneof("payload") == "started"
    assert next(events).chunk.content == "New answer"
    context.cancel()
    with pytest.raises(GeneratorExit):
        next(events)
    assert db.get_conversation_messages(user_id, conversation_id)[-1]["content"] == "Old answer"
```

- [ ] **Step 2:** Run both files. Expected: the 2 new tests FAIL.
- [ ] **Step 3:** Call `control.checkpoint()` in the wrapper before `dispatch_tool_call`, and at the top of `gemini_node`.
- [ ] **Step 4:** In `_stream_message_events`: re-check `cancelled` after the event loop, before saving; handle `TurnStopped` in the same handler as `GeneratorExit` and leave it as `GeneratorExit` (`raise GeneratorExit from None`).
- [ ] **Step 5:** Run `DATABASE_KEY=test-key uv run pytest backend tests -q`. Expected: all PASS.
- [ ] **Step 6:** In `CLAUDE.md`, remove the stopped-regeneration defect and restore pipeline item 6 to "A stopped regeneration keeps the old answer."
- [ ] **Step 7:** `git add backend tests && git commit -m "fix(agent): start no new work after Stop"`

### Task 6: Time limits

**Files:**
- Modify: `backend/service/main.py`, `backend/service/chat_service.py`
- Test: `tests/service/test_turn_control.py`, `backend/service/test_chat_stream.py`

**Interfaces:**
- Produces: `main.build_http_options() -> types.HttpOptions`; `chat_service.TURN_TIMEOUT_SECONDS = 180`.

- [ ] **Step 1: Write the tests**

```python
def test_gemini_requests_have_a_time_limit():
    options = build_http_options()
    assert options.timeout == 60_000  # milliseconds
    assert options.retry_options.attempts == 2
    assert options.retry_options.http_status_codes == [503]


def test_expired_turn_makes_no_model_call():
    client = _client(_response(text="unused"))
    control = TurnControl(deadline=time.monotonic() - 1)
    with pytest.raises(TurnTimedOut):
        list(runner.run_turn("hi", client, "m", [], 1, "r", control=control))
    client.models.generate_content_stream.assert_not_called()
```

```python
# backend/service/test_chat_stream.py
@pytest.mark.parametrize("limit, failure", [(-1, None), (180, httpx.ReadTimeout("slow"))])
def test_timeouts_end_with_an_error_and_save_nothing(chat_setup, monkeypatch, limit, failure):
    user_id, token, conversation_id, handler_for = chat_setup
    monkeypatch.setattr("backend.service.chat_service.TURN_TIMEOUT_SECONDS", limit)
    client = _GeminiClient([], failure=failure)

    events = list(handler_for(client).unary_stream(
        _request(conversation_id, mode="message"), _Context(token)))

    assert events[-1].WhichOneof("payload") == "error"
    assert db.get_conversation_messages(user_id, conversation_id) == []
```

- [ ] **Step 2:** Run both files with `-k "time_limit or expired_turn or timeouts"`. Expected: FAIL.
- [ ] **Step 3:** Move the retry settings into `build_http_options()` with `attempts=2` and `timeout=60_000`; use it in `main()`. Set `deadline=time.monotonic() + TURN_TIMEOUT_SECONDS` on the control. `TurnTimedOut` goes through the existing generic error path.
- [ ] **Step 4:** Run `DATABASE_KEY=test-key uv run pytest backend tests -q`. Expected: all PASS.
- [ ] **Step 5:** `git add backend tests && git commit -m "fix(agent): bound model requests and turns"`

### Task 7: Edits replace history only on success

**Files:**
- Modify: `backend/service/db.py`, `backend/service/chat_service.py`, `backend/orchestrator/websocket.py`, `frontend/src/chatStore.js`
- Test: `backend/service/test_chat_stream.py`, `tests/orchestrator/test_websocket.py`, `frontend/src/App.test.jsx`

**Interfaces:**
- Produces:
  - `db.get_edit_context(user_id, conversation_id, message_id) -> tuple[bool, list[dict]]`: `(False, [])` unless the target is the user's `user` message; history is `role`/`content` of earlier messages.
  - `db.replace_edited_turn(user_id, conversation_id, message_id, content, response, request_id="") -> bool`: one transaction that deletes later messages, updates the user message, inserts the reply, records `request_id`, and requeues indexing (follow `replace_assistant_response`).
  - `finishGeneration(conversationId)` returns the `loadMessages` promise.
  - `db.edit_conversation_message` stays for its RPC.

- [ ] **Step 1: Write the failing tests**

```python
# backend/service/test_chat_stream.py
@pytest.mark.parametrize("outcome", ["failed", "stopped", "blank"])
def test_unsuccessful_edit_keeps_the_original_messages(chat_setup, outcome):
    user_id, token, conversation_id, handler_for = chat_setup
    db.save_conversation(user_id, conversation_id, "Original", "Old answer", "seed")
    before = db.get_conversation_messages(user_id, conversation_id)
    failure = RuntimeError("down") if outcome == "failed" else None
    context = _Context(token)
    events = handler_for(_GeminiClient([_chunk("Partial")], failure=failure)).unary_stream(
        _request(conversation_id, message="   " if outcome == "blank" else "Edited",
                 request_id="edit", mode="edit", message_id=before[0]["id"]),
        context,
    )

    if outcome == "failed":
        list(events)
    elif outcome == "blank":
        with pytest.raises(_Abort):
            list(events)
    else:
        next(events)
        next(events)
        context.cancel()
        with pytest.raises(GeneratorExit):
            next(events)

    assert db.get_conversation_messages(user_id, conversation_id) == before
```

```python
# tests/orchestrator/test_websocket.py
@pytest.mark.asyncio
async def test_cancelled_edit_saves_nothing():
    stub = endless_stream(started(), chunk("partial", 0))
    assert await stop_reply(stub, LiveWebSocket(), mode="edit", message_id=11) == []
```

```javascript
// frontend/src/App.test.jsx
test("a stopped edit reopens the edit box with the new text", async () => {
  const page = await boot();
  await page.open("Chat A");
  page.click(page.buttons("Edit")[0]);
  fireEvent.change(page.$(".edit-box textarea"), { target: { value: "reworded" } });
  page.click(page.$(".edit-box .button.primary"));
  const { request_id } = page.socket.sentOfType("message").at(-1);

  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(20);

  assert.equal(page.$(".edit-box textarea").value, "reworded");
});
```

- [ ] **Step 2:** Run the backend files and `cd frontend && npm test`. Expected: new tests FAIL, except the `blank` case, which already passes and pins that behaviour.
- [ ] **Step 3:** Add both database functions. In `_load_history_for_mode`, the edit branch strips the message (blank raises `ValueError("Message content must not be empty.")`) and uses `get_edit_context`, writing nothing.
- [ ] **Step 4:** In `_stream_message_events`, save edits with `replace_edited_turn` (raise if it returns False), and save partial text on stop only when `mode == "message"`.
- [ ] **Step 5:** In `_save_stopped_reply`, return unless `gen.mode == "message"`.
- [ ] **Step 6:** In `handleServerEvent`, after a `cancelled` edit finishes loading, call `reopenRejectedEdit(chat, gen)`.
- [ ] **Step 7:** Run `DATABASE_KEY=test-key uv run pytest backend tests -q` and `cd frontend && npm test`. Expected: all PASS.
- [ ] **Step 8:** In `CLAUDE.md`, replace "**`edit` rewrites the database before generating.**" with "Edit and regenerate replace history only on success."; in item 6 say only a stopped normal message saves partial text.
- [ ] **Step 9:** `git add backend tests frontend/src && git commit -m "fix(chat): keep history when an edit does not finish"`

### Task 8: Say what changed after Stop

**Files:**
- Modify: `frontend/src/chatStore.js`
- Test: `frontend/src/App.test.jsx`

**Interfaces:**
- Produces: `describeChanges(toolResults) -> string[]` and `stopNotice(changes: string[], returned: boolean) -> string`.

- [ ] **Step 1: Write the failing test** (the existing "stopping before anything is saved" test must keep passing)

```javascript
test("stopping after a change says what was done", async () => {
  const page = await boot();
  const request_id = await sendInChatA(page, "add milk");
  page.socket.serverSend({
    type: "tool_result", conversation_id: 1, request_id, index: 0, tool: "create_task",
    result: { task_id: 7, title: "milk", status: "📌 Task added" },
  });
  page.socket.serverSend({ type: "cancelled", conversation_id: 1, request_id });
  await tick(20);

  assert.match(
    page.$(".notice").textContent,
    /Done before stopping: 📌 Task added: milk\. Other changes may also have completed\./,
  );
});
```

- [ ] **Step 2:** `cd frontend && npm test`. Expected: FAIL.
- [ ] **Step 3:** Implement:
  - `describeChanges` keeps results from the ten write tools (Task 3 list) that have a `status`, no `error`, and `success !== false`; each is `status` plus `": " + title` when present.
  - `stopNotice` joins, in order: `Stopped.`; `Your message is back in the box.` if `returned`; then `Done before stopping: <changes joined by "; ">. Other changes may also have completed.`, or, with no changes and `returned`, `Some changes may already have been made.`
  - On `cancelled`, set `generation.stopped = true` and `generation.changes`, and use `stopNotice`. In `loadMessages`, test `finished.stopped` instead of `chat.notice === STOPPED`.
- [ ] **Step 4:** `cd frontend && npm test && npm run build`. Expected: all PASS, build succeeds.
- [ ] **Step 5:** `git add frontend/src && git commit -m "feat(frontend): report changes made before Stop"`

### Task 9: Save memories only on request

**Files:**
- Modify: `backend/service/gemini_chat.py` (`SYSTEM_INSTRUCTION`, `save_memory` description), `README.md` (Long-Term Memory bullet)
- Test: `tests/service/test_intent_handler.py`

- [ ] **Step 1: Write the failing test**

```python
def test_memory_saving_requires_an_explicit_request():
    declaration = next(
        d for d in gemini_chat.FUNCTION_DECLARATIONS if d.name == "save_memory"
    )
    prompt = " ".join(gemini_chat.SYSTEM_INSTRUCTION.split())
    assert "only when the user explicitly asks" in prompt
    assert "without waiting for an explicit request" not in prompt
    assert "only when the user explicitly asks" in declaration.description
```

- [ ] **Step 2:** Run with `-k explicit_request`. Expected: FAIL.
- [ ] **Step 3:** Replace the sentences from "For every user message, consider" through "Do not duplicate memories." with:

```text
Save a memory with save_memory only when the user explicitly asks you to
remember something. Never save, update, or delete a memory on your own
initiative. Search memories for an existing equivalent first and do not
duplicate memories. Do not save temporary details, guesses, sensitive
information (including health, financial, legal, political, religious, or
sexual information), credentials, or personal facts about other people.
```

Set the declaration description to: `Save one concise, non-sensitive fact about the signed-in user as long-term memory. Use only when the user explicitly asks you to remember it; never save credentials or sensitive information.`

- [ ] **Step 4:** In `README.md`, say memories are saved when the user asks.
- [ ] **Step 5: Full verification:** `DATABASE_KEY=test-key make test`, then `cd frontend && npm test && npm run build`. Expected: all PASS.
- [ ] **Step 6:** `git add backend/service tests/service README.md && git commit -m "fix(agent): save memories only on request"`
