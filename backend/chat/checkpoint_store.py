"""A LangGraph checkpoint saver that writes to the encrypted app database.

Each conversation has one thread, ``"<user_id>:<conversation_id>"``. The saved
state is a record of the conversation's latest turn, not a source of truth:
every turn rebuilds the model's input from the ``messages`` table, so losing a
checkpoint loses nothing. Like every other database function, each call opens
its own short-lived connection; nothing here calls Gemini.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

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
from google.genai import types
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from backend.chat import db


def thread_id_for(user_id: int, conversation_id: int) -> str:
    """The checkpoint thread of one user's conversation."""
    return f"{int(user_id)}:{int(conversation_id)}"


def _owner(thread_id: str) -> tuple[int, int]:
    user_id, conversation_id = thread_id.split(":")
    return int(user_id), int(conversation_id)


def _thread_config(thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> RunnableConfig:
    return {"configurable": {
        "thread_id": thread_id,
        "checkpoint_ns": checkpoint_ns,
        "checkpoint_id": checkpoint_id,
    }}


# Types outside LangGraph's own safe list that the agent state holds. Loading
# is strict: anything else is refused instead of being trusted with a warning.
ALLOWED_TYPES = [("google.genai.types", "Content")]


IMAGE_OMITTED = "[image omitted from checkpoint]"


def strip_images(value: Any) -> Any:
    """A copy of ``value`` with every image part replaced by a text note.

    The checkpoint is only a record of the turn, so uploaded image bytes must
    not be stored in it. The live graph state is never touched: containers
    and Contents that hold an image are copied, everything else is shared.
    """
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


class SqlCipherSaver(BaseCheckpointSaver[str]):
    """Checkpoints in ``agent_checkpoints`` / ``agent_checkpoint_writes``."""

    def __init__(self) -> None:
        super().__init__(serde=JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_TYPES))

    def _tuple(self, conn, row) -> CheckpointTuple:
        thread_id, ns, checkpoint_id = row["thread_id"], row["checkpoint_ns"], row["checkpoint_id"]
        writes = conn.execute(
            """SELECT task_id, channel, value_type, value FROM agent_checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                ORDER BY task_id, idx""",
            (thread_id, ns, checkpoint_id),
        ).fetchall()
        parent = row["parent_checkpoint_id"]
        return CheckpointTuple(
            config=_thread_config(thread_id, ns, checkpoint_id),
            checkpoint=self.serde.loads_typed((row["checkpoint_type"], row["checkpoint"])),
            metadata=self.serde.loads_typed((row["metadata_type"], row["metadata"])),
            parent_config=_thread_config(thread_id, ns, parent) if parent else None,
            pending_writes=[
                (w["task_id"], w["channel"], self.serde.loads_typed((w["value_type"], w["value"])))
                for w in writes
            ],
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        raw = get_raw(thread_id, ns, checkpoint_id or "")
        if raw is None:
            return None
        return CheckpointTuple(
            config=_thread_config(thread_id, ns, raw["checkpoint_id"]),
            checkpoint=self.serde.loads_typed((raw["checkpoint_type"], raw["checkpoint"])),
            metadata=self.serde.loads_typed((raw["metadata_type"], raw["metadata"])),
            parent_config=(_thread_config(thread_id, ns, raw["parent_checkpoint_id"])
                           if raw["parent_checkpoint_id"] else None),
            pending_writes=[
                (w["task_id"], w["channel"], self.serde.loads_typed((w["value_type"], w["value"])))
                for w in raw["writes"]
            ],
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        query = "SELECT * FROM agent_checkpoints WHERE 1 = 1"
        params: list[Any] = []
        if config:
            configurable = config["configurable"]
            query += " AND thread_id = ?"
            params.append(configurable["thread_id"])
            if configurable.get("checkpoint_ns") is not None:
                query += " AND checkpoint_ns = ?"
                params.append(configurable["checkpoint_ns"])
            if checkpoint_id := get_checkpoint_id(config):
                query += " AND checkpoint_id = ?"
                params.append(checkpoint_id)
        if before and (before_id := get_checkpoint_id(before)):
            query += " AND checkpoint_id < ?"
            params.append(before_id)
        query += " ORDER BY checkpoint_id DESC"
        conn = db.get_connection()
        try:
            rows = conn.execute(query, params).fetchall()
            found = 0
            for row in rows:
                item = self._tuple(conn, row)
                if filter and any(item.metadata.get(k) != v for k, v in filter.items()):
                    continue
                if limit is not None and found >= limit:
                    break
                found += 1
                yield item
        finally:
            conn.close()

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        ns = configurable.get("checkpoint_ns", "")
        checkpoint_type, checkpoint_blob = self.serde.dumps_typed(strip_images(checkpoint))
        metadata_type, metadata_blob = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )
        put_raw(thread_id, ns, checkpoint["id"], configurable.get("checkpoint_id") or "",
                checkpoint_type, checkpoint_blob, metadata_type, metadata_blob)
        return _thread_config(thread_id, ns, checkpoint["id"])

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        key = (configurable["thread_id"], configurable.get("checkpoint_ns", ""),
               configurable["checkpoint_id"])
        rows = []
        for index, (channel, value) in enumerate(writes):
            value_type, value_blob = self.serde.dumps_typed(strip_images(value))
            rows.append((WRITES_IDX_MAP.get(channel, index), channel, value_type, value_blob))
        # Special writes (errors, interrupts) replace; ordinary ones keep the first.
        replace = all(channel in WRITES_IDX_MAP for channel, _ in writes)
        put_writes_raw(*key, task_id, task_path, rows, replace)

    def delete_thread(self, thread_id: str) -> None:
        conn = db.get_connection()
        try:
            with conn:
                conn.execute("DELETE FROM agent_checkpoints WHERE thread_id = ?", (thread_id,))
        finally:
            conn.close()

    def keep_latest(self, thread_id: str) -> None:
        """Drop every checkpoint of a thread except its newest one."""
        conn = db.get_connection()
        try:
            with conn:
                conn.execute(
                    """DELETE FROM agent_checkpoints
                        WHERE thread_id = ? AND checkpoint_id <> (
                            SELECT MAX(checkpoint_id) FROM agent_checkpoints
                             WHERE thread_id = ?)""",
                    (thread_id, thread_id),
                )
        finally:
            conn.close()

    # Async twins for graph.astream: each runs its sync method in a thread,
    # so no SQLite call blocks the event loop.
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)

    def get_next_version(self, current: str | None, channel: None) -> str:
        # Same format as LangGraph's in-memory saver: sortable and unique.
        number = 0 if current is None else int(str(current).split(".")[0])
        return f"{number + 1:032}.{random.random():016}"


__all__ = ["SqlCipherSaver", "thread_id_for"]


_saver: SqlCipherSaver | None = None


def owns_thread(user_id: int, thread_id: str) -> bool:
    """True when ``thread_id`` names one of ``user_id``'s own conversations."""
    try:
        owner, _ = _owner(thread_id)
    except (ValueError, IndexError):
        return False
    return owner == user_id


def get_raw(thread_id: str, ns: str, checkpoint_id: str) -> dict | None:
    """The newest checkpoint of a thread (or the named one), blobs as stored."""
    query = "SELECT * FROM agent_checkpoints WHERE thread_id = ? AND checkpoint_ns = ?"
    params: list[Any] = [thread_id, ns]
    if checkpoint_id:
        query += " AND checkpoint_id = ?"
        params.append(checkpoint_id)
    query += " ORDER BY checkpoint_id DESC LIMIT 1"
    conn = db.get_connection()
    try:
        row = conn.execute(query, params).fetchone()
        if row is None:
            return None
        writes = conn.execute(
            """SELECT task_id, idx, channel, value_type, value FROM agent_checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                ORDER BY task_id, idx""",
            (thread_id, ns, row["checkpoint_id"]),
        ).fetchall()
        return {
            "checkpoint_id": row["checkpoint_id"],
            "parent_checkpoint_id": row["parent_checkpoint_id"] or "",
            "checkpoint_type": row["checkpoint_type"], "checkpoint": row["checkpoint"],
            "metadata_type": row["metadata_type"], "metadata": row["metadata"],
            "writes": [dict(w) for w in writes],
        }
    finally:
        conn.close()


def put_raw(thread_id: str, ns: str, checkpoint_id: str, parent_id: str,
            checkpoint_type: str, checkpoint: bytes, metadata_type: str,
            metadata: bytes) -> None:
    user_id, conversation_id = _owner(thread_id)
    conn = db.get_connection()
    try:
        with conn:
            conn.execute(
                """INSERT OR REPLACE INTO agent_checkpoints
                   (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                    user_id, conversation_id, checkpoint_type, checkpoint,
                    metadata_type, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (thread_id, ns, checkpoint_id, parent_id or None, user_id, conversation_id,
                 checkpoint_type, checkpoint, metadata_type, metadata),
            )
    finally:
        conn.close()


def put_writes_raw(thread_id: str, ns: str, checkpoint_id: str, task_id: str,
                   task_path: str, writes: Sequence[tuple[int, str, str, bytes]],
                   replace: bool) -> None:
    """Store ``(idx, channel, value_type, value)`` writes for one task."""
    verb = "REPLACE" if replace else "IGNORE"
    conn = db.get_connection()
    try:
        with conn:
            conn.executemany(
                f"""INSERT OR {verb} INTO agent_checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                     channel, value_type, value, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [(thread_id, ns, checkpoint_id, task_id, idx, channel, vtype, value, task_path)
                 for idx, channel, vtype, value in writes],
            )
    finally:
        conn.close()


def agent_saver() -> SqlCipherSaver:
    """The one saver the agent's graph is compiled with (it holds no state)."""
    global _saver
    if _saver is None:
        _saver = SqlCipherSaver()
    return _saver


def turn_checkpoint(user_id: int, conversation_id: int | None):
    """(checkpointer, thread id) for a turn, or (None, None) when not saved."""
    if conversation_id is None:
        return None, None
    return agent_saver(), thread_id_for(user_id, conversation_id)


def forget_unparked(conn, user_id: int) -> None:
    """Drop the user's saved states, except threads parked at an interrupt
    (journal or tracker saves waiting for the user), which hold no
    conversation text (confirm.park_records_node)."""
    conn.execute(
        """DELETE FROM agent_checkpoints
            WHERE user_id = ? AND NOT EXISTS (
                SELECT 1 FROM agent_checkpoint_writes AS w
                 WHERE w.thread_id = agent_checkpoints.thread_id
                   AND w.checkpoint_ns = agent_checkpoints.checkpoint_ns
                   AND w.checkpoint_id = agent_checkpoints.checkpoint_id
                   AND w.channel = '__interrupt__')""",
        (user_id,),
    )
