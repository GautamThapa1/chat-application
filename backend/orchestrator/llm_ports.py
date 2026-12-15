"""The LLM library's ports for a turn the orchestrator runs (plan 3).

``RemoteData`` (``ports.ChatData``) and ``RemoteRecords`` (``ports.RecordsPort``)
call chat's ``CallData`` RPC; ``RpcCheckpointSaver`` keeps LangGraph state in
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

from backend.generated import chat_pb2
from backend.llm import ports
from backend.orchestrator.grpc_session import Identity, internal_metadata

DATA_TIMEOUT_SECONDS = 30

_ERRORS = {
    "invalid_input": ports.InvalidInput,
    "idempotency_conflict": ports.IdempotencyConflict,
    "records_unavailable": ports.RecordsUnavailable,
}


# The identity of the turn running in this context (worker threads started with
# asyncio.to_thread inherit it). RemoteRecords is the library's one process-wide
# records port, so it takes the user from here.
_turn_identity: ContextVar[Identity | None] = ContextVar("turn_identity", default=None)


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
    """``ports.ChatData`` over chat's ``CallData``."""

    protocol = ports.ChatData

    # A create keyed on the turn: the *_request methods return what to create,
    # and run_turn_create sends it as one turn_create call (its execute
    # callable stays in chat).
    def note_save_request(self, user_id: int, title: str, content: str) -> tuple:
        return ("note", {"title": title, "content": content}, None)

    def memory_save_request(self, user_id: int, title: str, content: str) -> tuple:
        return ("memory", {"title": title, "content": content}, None)

    def create_task_request(self, user_id: int, title: str, due_at_local: str) -> tuple:
        return ("task", {"title": title, "due_at_local": due_at_local}, None)

    def run_turn_create(self, user_id: int, key: str, operation: str, payload: dict,
                        execute: Any, claimed: set) -> tuple[str, dict, str]:
        if user_id != self._identity.user_id:
            raise PermissionError("A port call named another user.")
        found = self._send("turn_create", {
            "kind": operation, "key": key, **payload,
            "claimed": [list(pair) for pair in claimed],
        })
        claimed.update(tuple(pair) for pair in found["claimed"])
        return found["outcome"], found["item"], found["used"]


class RemoteRecords(_Remote):
    """``ports.RecordsPort`` over chat's ``CallData`` (chat calls records)."""

    protocol = ports.RecordsPort
    _pure = frozenset({"journal_validate_fields", "journal_entry_version", "tracker_version"})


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
