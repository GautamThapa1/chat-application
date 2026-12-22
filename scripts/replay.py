"""Record Gemini's answers once and play them back with no network.

Used by offline_evals.py. A recording holds the answers in the order they came
and a hash of each request, so a replay can tell when the code now asks
something else ("stale"). Embeddings are found by their text, not their order.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from types import SimpleNamespace
from typing import Any

import time_machine
from google.genai import types

from backend.llm.fake_async import as_async_client

# Differ on every run without changing what is asked: random ids, and clock
# times (SQLite stamps rows with the real clock, which `at` cannot stop).
_ID = re.compile(r"\b(?:[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}|[0-9a-f]{16,})\b")
_TIME = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d)?(?:\.\d+)?")
# Never saved: Gemini's opaque signatures, and what only identifies the reply.
_DROPPED = {"thought_signature", "sdk_http_response", "response_id"}


class NoRecording(RuntimeError):
    """The code asked for something the recording does not hold."""


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if k not in _DROPPED}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _hash(value: Any) -> str:
    asked = json.dumps(_plain(value), sort_keys=True, default=str)
    return hashlib.sha256(_TIME.sub("<time>", _ID.sub("<id>", asked)).encode()).hexdigest()


def request_hash(contents: Any, config: Any) -> dict[str, str]:
    """Apart, so a new prompt can be told from code that acted differently."""
    return {"prompt": _hash(config), "contents": _hash(contents)}


def vector_key(model: str, task_type: str, text: str) -> str:
    return hashlib.sha256(json.dumps([model, task_type, text]).encode()).hexdigest()


def _embedding_key(model: str, contents: Any, config: Any) -> str:
    return vector_key(model, str(config.task_type), str(contents))


async def _one_token(**_: Any) -> Any:
    """Cases are short: counting would only spend calls, and replays need none."""
    return SimpleNamespace(total_tokens=1)


class Recorder:
    """A Gemini client that passes calls on and keeps the finished answers."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._aio = getattr(client, "aio", None) or as_async_client(client)
        self.calls: list[dict] = []
        self.vectors: dict[str, list[float]] = {}
        self.asked = 0  # calls made, failed ones too: they count toward the quota
        self.models = SimpleNamespace(embed_content=self._embed)
        self.aio = SimpleNamespace(models=SimpleNamespace(
            generate_content_stream=self._stream, count_tokens=_one_token))

    async def _stream(self, *, model: str, contents: Any, config: Any) -> Any:
        self.asked += 1
        request = request_hash(contents, config)  # before the caller changes the list
        stream = await self._aio.models.generate_content_stream(
            model=model, contents=contents, config=config)

        async def passed_on():
            chunks = []
            async for chunk in stream:
                chunks.append(_plain(chunk))
                yield chunk
            self.calls.append({"request": request, "chunks": chunks})

        return passed_on()

    def _embed(self, *, model: str, contents: Any, config: Any) -> Any:
        self.asked += 1
        response = self._client.models.embed_content(
            model=model, contents=contents, config=config)
        self.vectors[_embedding_key(model, contents, config)] = list(
            response.embeddings[0].values)
        return response


class Player:
    """The same client from a recording; it never reaches the network."""

    def __init__(self, calls: list[dict], vectors: dict[str, list[float]]) -> None:
        self._calls, self._vectors, self._next = calls, vectors, 0
        # The prompt or the message changed, so the answers belong to an older one.
        self.stale = False
        self.changed_call: int | None = None  # the first call asked differently, from 1
        self.missing = False  # an answer the recording does not hold was asked for
        self.models = SimpleNamespace(embed_content=self._embed)
        self.aio = SimpleNamespace(models=SimpleNamespace(
            generate_content_stream=self._stream, count_tokens=_one_token))

    def unused(self) -> int:
        return len(self._calls) - self._next

    async def _stream(self, *, model: str, contents: Any, config: Any) -> Any:
        if not self.unused():
            self.missing = True
            raise NoRecording("ran out of recorded answers")
        call = self._calls[self._next]
        self._next += 1
        now, then = request_hash(contents, config), call["request"]
        if now != then:
            self.changed_call = self.changed_call or self._next
            if now["prompt"] != then["prompt"] or self._next == 1:
                self.stale = True

        async def played():
            for chunk in call["chunks"]:
                yield types.GenerateContentResponse.model_validate(chunk)

        return played()

    def _embed(self, *, model: str, contents: Any, config: Any) -> Any:
        values = self._vectors.get(_embedding_key(model, contents, config))
        if values is None:
            self.missing = True  # callers may fall back to keywords and hide it
            raise NoRecording("no recorded embedding for this text")
        return types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=values)])


@contextlib.contextmanager
def at(timestamp: float):
    """Stop the wall clock at `timestamp`. Turn deadlines use the monotonic one."""
    with time_machine.travel(timestamp, tick=False):
        yield
