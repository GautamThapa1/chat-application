"""The LLM library's ports for a turn the orchestrator runs (plans 3 and 2b).

``RemoteData`` (``ports.ChatData``) calls records for notes, memories and tasks
and chat's ``CallData`` for the rest; ``RecordsAdapter`` (``ports.RecordsPort``)
calls records; ``RpcCheckpointSaver`` keeps LangGraph state in
chat through the checkpoint RPCs. Every call carries the turn's identity, and
chat takes the user from it: a ``user_id`` the library passes that is not the
identity's user is refused here, before anything is sent.

The library calls ports from worker threads, so these use a synchronous stub.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import random
from collections.abc import AsyncIterator, Iterator, Sequence
from contextvars import ContextVar
from datetime import date
from typing import Any

from google.genai import types
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

import grpc

from backend.generated import chat_pb2, records_pb2
from backend.llm import ports
from backend.orchestrator import record_logic, records_client
from backend.orchestrator.grpc_session import Identity, internal_metadata

DATA_TIMEOUT_SECONDS = 30

_RAISE = object()

# Records' status codes for errors the model or user should read.
_RECORDS_ERRORS = {
    grpc.StatusCode.ALREADY_EXISTS: ports.IdempotencyConflict,
    grpc.StatusCode.INVALID_ARGUMENT: ports.InvalidInput,
}

_ERRORS = {
    "invalid_input": ports.InvalidInput,
    "idempotency_conflict": ports.IdempotencyConflict,
    "records_unavailable": ports.RecordsUnavailable,
}


# The identity of the turn running in this context (worker threads started with
# asyncio.to_thread inherit it). RecordsAdapter is the library's one process-wide
# records port, so it takes the user from here.
_turn_identity: ContextVar[Identity | None] = ContextVar("turn_identity", default=None)


def current_identity() -> Identity | None:
    """The identity of the turn or card answer running in this context."""
    return _turn_identity.get()


@contextlib.contextmanager
def turn_identity(identity: Identity):
    token = _turn_identity.set(identity)
    try:
        yield
    finally:
        _turn_identity.reset(token)


class _Remote:
    """Calls ``CallData`` for the methods of ``protocol``, as ``identity``."""

    protocol: type = object
    _pure: frozenset[str] = frozenset()  # methods that take no user_id

    def __init__(self, stub, identity: Identity | None = None) -> None:
        self._stub = stub
        self._fixed = identity  # None: the current turn's (turn_identity)

    @property
    def _identity(self) -> Identity:
        found = self._fixed or _turn_identity.get()
        if found is None:
            raise RuntimeError("No turn identity for a port call.")
        return found

    def _metadata(self) -> tuple:
        return internal_metadata(self._identity.user_id, self._identity.timezone)

    def _send(self, method: str, args: dict) -> Any:
        response = self._stub.CallData(
            chat_pb2.DataCallRequest(method=method, args_json=json.dumps(args)),
            metadata=self._metadata(), timeout=DATA_TIMEOUT_SECONDS,
        )
        if response.error_kind:
            raise _ERRORS.get(response.error_kind, RuntimeError)(response.error_message)
        return json.loads(response.result_json or "null")

    def _call(self, method: str, *args, **kwargs) -> Any:
        bound = inspect.signature(getattr(self.protocol, method)).bind(None, *args, **kwargs)
        arguments = dict(bound.arguments)
        arguments.pop("self")
        if method not in self._pure:
            if arguments.pop("user_id") != self._identity.user_id:
                raise PermissionError("A port call named another user.")
        return self._send(method, {name: value.isoformat() if isinstance(value, date) else value
                                   for name, value in arguments.items()})

    def __getattr__(self, method: str):
        if method.startswith("_") or not hasattr(self.protocol, method):
            raise AttributeError(method)
        return lambda *args, **kwargs: self._call(method, *args, **kwargs)


class RemoteData(_Remote):
    """``ports.ChatData``: notes, memories, tasks and turn creates in records
    (plan 2b); the turn seed, web-search quota, delete cards, timezone and
    journal-question state still over chat's ``CallData``."""

    protocol = ports.ChatData

    def __init__(self, stub, identity: Identity | None = None, *, records=None) -> None:
        super().__init__(stub, identity)
        self._records = records

    def _own(self, user_id: int) -> None:
        if user_id != self._identity.user_id:
            raise PermissionError("A port call named another user.")

    def _rpc(self, method: str, message, *, missing: Any = _RAISE) -> Any:
        try:
            return getattr(self._records, method)(
                message, metadata=self._metadata(), timeout=DATA_TIMEOUT_SECONDS)
        except grpc.RpcError as exc:
            code = exc.code() if hasattr(exc, "code") else None
            if code == grpc.StatusCode.NOT_FOUND and missing is not _RAISE:
                return missing
            error = _RECORDS_ERRORS.get(code)
            if error is not None:
                raise error(exc.details() or "Invalid request.") from None
            raise

    # Notes and memories
    def _save(self, kind: str, user_id: int, title: str, content: str, key: str) -> dict:
        self._own(user_id)
        return json.loads(self._rpc("SaveItem", records_pb2.SaveItemRequest(
            kind=kind, title=title, content=content, key=key)).item_json)

    def _update(self, kind: str, user_id: int, item_id: int, title: str, content: str,
                key: str, expected: dict | None) -> dict:
        self._own(user_id)
        return json.loads(self._rpc("UpdateItem", records_pb2.UpdateItemRequest(
            kind=kind, id=item_id, title=title, content=content, key=key,
            expected_json=json.dumps(expected) if expected is not None else "")).item_json)

    def _search(self, kind: str, user_id: int, keyword: str, vector=(), model: str = "",
                limit: int = 20) -> list[dict]:
        self._own(user_id)
        return json.loads(self._rpc("SearchItems", records_pb2.SearchItemsRequest(
            kind=kind, keyword=keyword, query_vector=list(vector), model=model,
            limit=limit)).items_json)

    def _title(self, kind: str, user_id: int, item_id: int) -> str | None:
        self._own(user_id)
        found = self._rpc("GetItem", records_pb2.ItemRef(kind=kind, id=item_id), missing=None)
        return None if found is None else json.loads(found.item_json)["title"]

    def save_note_idempotent(self, user_id, title, content, idempotency_key):
        return self._save("note", user_id, title, content, idempotency_key)

    def update_note_idempotent(self, user_id, note_id, title, content, idempotency_key,
                               expected=None):
        return self._update("note", user_id, note_id, title, content, idempotency_key,
                            expected)

    def search_notes(self, user_id, keyword):
        return self._search("note", user_id, keyword)

    def search_notes_hybrid(self, user_id, keyword, query_embedding, model, limit=20):
        return self._search("note", user_id, keyword, query_embedding, model, limit)

    def note_title(self, user_id, note_id):
        return self._title("note", user_id, note_id)

    def save_memory_idempotent(self, user_id, title, content, idempotency_key):
        return self._save("memory", user_id, title, content, idempotency_key)

    def update_memory_idempotent(self, user_id, memory_id, title, content, idempotency_key,
                                 expected=None):
        return self._update("memory", user_id, memory_id, title, content, idempotency_key,
                            expected)

    def search_memories(self, user_id, keyword):
        return self._search("memory", user_id, keyword)

    def search_memories_hybrid(self, user_id, keyword, query_embedding, model, limit=20):
        return self._search("memory", user_id, keyword, query_embedding, model, limit)

    def list_memories(self, user_id, limit=20, offset=0):
        self._own(user_id)
        page = self._rpc("ListItems", records_pb2.ListItemsRequest(
            kind="memory", limit=limit, offset=offset))
        return json.loads(page.items_json), page.total_count

    def memory_title(self, user_id, memory_id):
        return self._title("memory", user_id, memory_id)

    # Tasks
    def create_task_idempotent(self, user_id, title, due_at_local, idempotency_key):
        self._own(user_id)
        return json.loads(self._rpc("CreateTask", records_pb2.CreateTaskRequest(
            title=title, due_at_local=due_at_local, key=idempotency_key)).task_json)

    def update_task_idempotent(self, user_id, task_id, title, due_at_local,
                               idempotency_key):
        """None keeps the title or the deadline; an empty deadline clears it."""
        self._own(user_id)
        return json.loads(self._rpc("UpdateTask", records_pb2.UpdateTaskRequest(
            id=task_id, title=title or "", due_at_local=due_at_local or "",
            keep_deadline=due_at_local is None, deadline_only=True,
            key=idempotency_key)).task_json)

    def complete_task_idempotent(self, user_id, task_id, idempotency_key):
        self._own(user_id)
        done = self._rpc("CompleteTask", records_pb2.TaskWrite(id=task_id, key=idempotency_key))
        return {"success": done.success}

    def get_tasks(self, user_id):
        self._own(user_id)
        return json.loads(self._rpc("ListTasks", records_pb2.Empty()).tasks_json)

    def _task(self, user_id: int, task_id: int) -> dict | None:
        self._own(user_id)
        found = self._rpc("GetTask", records_pb2.TaskRef(id=task_id), missing=None)
        return None if found is None else json.loads(found.task_json)

    def task_title(self, user_id, task_id):
        task = self._task(user_id, task_id)
        return None if task is None else task["title"]

    def open_task_title(self, user_id, task_id):
        task = self._task(user_id, task_id)
        return None if task is None or task["completed"] else task["title"]

    # A create keyed on the turn: the *_request methods return what to create,
    # and run_turn_create sends it as one TurnCreate (records runs it).
    def note_save_request(self, user_id: int, title: str, content: str) -> tuple:
        return ("note", {"title": title, "content": content}, None)

    def memory_save_request(self, user_id: int, title: str, content: str) -> tuple:
        return ("memory", {"title": title, "content": content}, None)

    def create_task_request(self, user_id: int, title: str, due_at_local: str) -> tuple:
        return ("task", {"title": title, "due_at_local": due_at_local}, None)

    def run_turn_create(self, user_id: int, key: str, operation: str, payload: dict,
                        execute: Any, claimed: set) -> tuple[str, dict, str]:
        self._own(user_id)
        found = self._rpc("TurnCreate", records_pb2.TurnCreateRequest(
            kind=operation, key=key, fields_json=json.dumps(payload),
            claimed=[records_pb2.ClaimedItem(operation=op, id=i) for op, i in claimed]))
        claimed.update((c.operation, c.id) for c in found.claimed)
        return found.outcome, json.loads(found.item_json), found.used_key


class RecordsAdapter:
    """``ports.RecordsPort`` straight to records (plan 2b): the user's calls
    carry the identity of the turn or card answer running in this context."""

    def normalize(self, user_id: int, type_name: str, action: str, fields: dict,
                  source_text: str = "") -> dict:
        return records_client.client().normalize(user_id, type_name, action, fields,
                                                 source_text)

    # Journal
    def journal_validate_fields(self, raw: dict) -> dict:
        return record_logic.validate_journal(raw)

    def journal_matching_ids(self, user_id: int, start: date | None, end: date | None,
                             category: str = "", topic: str = "",
                             query_vector: list[float] | None = None,
                             model: str = "") -> list[int]:
        return records_client.client().journal_search(user_id, start, end, category, topic,
                                                      query_vector, model)

    def journal_get_entries(self, user_id: int, ids: list[int]) -> list[dict]:
        return records_client.client().journal_get(user_id, ids)

    def journal_get_entry(self, user_id: int, entry_id: int) -> dict | None:
        return record_logic.get_entry(user_id, entry_id)

    def journal_entry_version(self, entry: dict) -> str:
        return entry.get("version") or record_logic.entry_version(entry)

    def apply_record_proposal(self, user_id: int, conversation_id: int, proposal: dict,
                              edits: dict | None) -> dict:
        return record_logic.apply(user_id, conversation_id, proposal, edits)

    # News
    def search_news(self, user_id: int, query: str, query_vector: list[float] | None,
                    model: str, days: int, limit: int = 10,
                    latest: bool = False) -> list[dict]:
        return records_client.client().news_search(user_id, query, query_vector, model,
                                                   days, limit, latest)

    # Books
    def books_enabled(self, user_id: int) -> bool:
        return records_client.client().books_enabled(user_id)

    def book_list(self, user_id: int, start: date | None, end: date | None) -> list[dict]:
        return records_client.client().book_list(user_id, start, end)[0]

    def book_get(self, user_id: int, book_id: int) -> dict | None:
        return records_client.client().book_get(user_id, book_id)

    def saved_from_message(self, user_id: int, type_name: str, conversation_id: int,
                           source_hash: str) -> list[int]:
        return records_client.client().saved_from_message(user_id, type_name,
                                                          conversation_id, source_hash)

    # Trackers
    def tracker_get_record(self, user_id: int, record_id: int) -> dict | None:
        return records_client.client().tracker_get(user_id, record_id)

    def tracker_version(self, record: dict) -> str:
        return record_logic.tracker_version(record)

    def tracker_totals(self, user_id: int, start: date | None, end: date | None,
                       category: str = "", unit: str = "") -> dict:
        return records_client.client().tracker_totals(user_id, start, end, category, unit)

    def tracker_records_from_message(self, user_id: int, conversation_id: int,
                                     source_hash: str, since: int) -> list[dict]:
        return records_client.client().tracker_recent(user_id, conversation_id, source_hash,
                                                      since)

    def tracker_newest_record_from(self, user_id: int, conversation_id: int) -> dict | None:
        return records_client.client().tracker_newest(user_id, conversation_id)

    def tracker_list_records(self, user_id: int, start: date | None = None,
                             end: date | None = None, category: str = "") -> list[dict]:
        hidden = ("source_hash", "version", "conversation_id")
        return [{k: v for k, v in record.items() if k not in hidden}
                for record in records_client.client().tracker_list(
                    user_id, start, end, category)[0]]


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
# Kept equal to backend/chat/checkpoint_store.py (the layout forbids sharing).
ALLOWED_TYPES = [("google.genai.types", "Content")]
IMAGE_OMITTED = "[image omitted from checkpoint]"


def strip_images(value: Any) -> Any:
    """A copy of ``value`` with every image part replaced by a text note, so
    uploaded file bytes never reach a checkpoint."""
    if isinstance(value, types.Part):
        return types.Part.from_text(text=IMAGE_OMITTED) if value.inline_data else value
    if isinstance(value, types.Content):
        if not any(part.inline_data for part in value.parts or []):
            return value
        return types.Content(role=value.role, parts=[strip_images(p) for p in value.parts])
    if isinstance(value, dict):
        return {key: strip_images(item) for key, item in value.items()}
    if isinstance(value, list):
        return [strip_images(item) for item in value]
    if isinstance(value, tuple) and type(value) is tuple:
        return tuple(strip_images(item) for item in value)
    return value


def _config(thread_id: str, ns: str, checkpoint_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns,
                             "checkpoint_id": checkpoint_id}}


class RpcCheckpointSaver(BaseCheckpointSaver[str]):
    """LangGraph checkpoints in chat's database, through chat's RPCs."""

    def __init__(self, stub, identity: Identity) -> None:
        super().__init__(serde=JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_TYPES))
        self._stub = stub
        self._identity = identity

    def _metadata(self) -> tuple:
        return internal_metadata(self._identity.user_id, self._identity.timezone)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        ns = configurable.get("checkpoint_ns", "")
        found = self._stub.GetCheckpoint(
            chat_pb2.GetCheckpointRequest(thread_id=thread_id, checkpoint_ns=ns,
                                          checkpoint_id=get_checkpoint_id(config) or ""),
            metadata=self._metadata(), timeout=DATA_TIMEOUT_SECONDS,
        )
        if not found.found:
            return None
        return CheckpointTuple(
            config=_config(thread_id, ns, found.checkpoint_id),
            checkpoint=self.serde.loads_typed((found.checkpoint_type, found.checkpoint)),
            metadata=self.serde.loads_typed((found.metadata_type, found.metadata)),
            parent_config=(_config(thread_id, ns, found.parent_checkpoint_id)
                           if found.parent_checkpoint_id else None),
            pending_writes=[(w.task_id, w.channel, self.serde.loads_typed((w.value_type, w.value)))
                            for w in found.writes],
        )

    def list(self, config: RunnableConfig | None, *, filter: dict[str, Any] | None = None,
             before: RunnableConfig | None = None,
             limit: int | None = None) -> Iterator[CheckpointTuple]:
        # Chat keeps only a thread's latest checkpoint, so that is all there is.
        if config is None or before is not None:
            return
        found = self.get_tuple(config)
        if found and not (filter and any(found.metadata.get(k) != v for k, v in filter.items())):
            yield found

    def put(self, config: RunnableConfig, checkpoint: Checkpoint,
            metadata: CheckpointMetadata, new_versions: ChannelVersions) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        ns = configurable.get("checkpoint_ns", "")
        checkpoint_type, checkpoint_blob = self.serde.dumps_typed(strip_images(checkpoint))
        metadata_type, metadata_blob = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata))
        self._stub.PutCheckpoint(
            chat_pb2.PutCheckpointRequest(
                thread_id=thread_id, checkpoint_ns=ns, checkpoint_id=checkpoint["id"],
                parent_checkpoint_id=configurable.get("checkpoint_id") or "",
                checkpoint_type=checkpoint_type, checkpoint=checkpoint_blob,
                metadata_type=metadata_type, metadata=metadata_blob),
            metadata=self._metadata(), timeout=DATA_TIMEOUT_SECONDS,
        )
        return _config(thread_id, ns, checkpoint["id"])

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]],
                   task_id: str, task_path: str = "") -> None:
        configurable = config["configurable"]
        rows = []
        for index, (channel, value) in enumerate(writes):
            value_type, value_blob = self.serde.dumps_typed(strip_images(value))
            rows.append(chat_pb2.CheckpointWrite(
                task_id=task_id, idx=WRITES_IDX_MAP.get(channel, index), channel=channel,
                value_type=value_type, value=value_blob))
        self._stub.PutCheckpointWrites(
            chat_pb2.PutCheckpointWritesRequest(
                thread_id=configurable["thread_id"],
                checkpoint_ns=configurable.get("checkpoint_ns", ""),
                checkpoint_id=configurable["checkpoint_id"], task_id=task_id,
                task_path=task_path, writes=rows,
                # Special writes (errors, interrupts) replace; ordinary ones keep the first.
                replace=all(channel in WRITES_IDX_MAP for channel, _ in writes)),
            metadata=self._metadata(), timeout=DATA_TIMEOUT_SECONDS,
        )

    def delete_thread(self, thread_id: str) -> None:
        self._stub.DeleteCheckpointThread(
            chat_pb2.DeleteCheckpointThreadRequest(thread_id=thread_id),
            metadata=self._metadata(), timeout=DATA_TIMEOUT_SECONDS)

    def keep_latest(self, thread_id: str) -> None:
        self._stub.KeepLatestCheckpoint(
            chat_pb2.KeepLatestCheckpointRequest(thread_id=thread_id),
            metadata=self._metadata(), timeout=DATA_TIMEOUT_SECONDS)

    # Async twins for graph.astream: each runs its sync method in a thread.
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(self, config: RunnableConfig | None, *,
                    filter: dict[str, Any] | None = None, before: RunnableConfig | None = None,
                    limit: int | None = None) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit)))
        for item in items:
            yield item

    async def aput(self, config: RunnableConfig, checkpoint: Checkpoint,
                   metadata: CheckpointMetadata, new_versions: ChannelVersions) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]],
                          task_id: str, task_path: str = "") -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)

    def get_next_version(self, current: str | None, channel: None) -> str:
        # Same format as chat's saver: sortable and unique.
        number = 0 if current is None else int(str(current).split(".")[0])
        return f"{number + 1:032}.{random.random():016}"
