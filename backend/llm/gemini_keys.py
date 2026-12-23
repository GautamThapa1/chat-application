"""One Gemini client over several keys: a call refused for its key's limit is
made again with the next key.

Google counts limits per project and model, so a spare key only helps if it
belongs to another project.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from google import genai
from google.genai import errors

from backend.llm import api_keys, gemini_errors

NAME = "GEMINI_API_KEY"
_QUOTA_ZONE = ZoneInfo("America/Los_Angeles")  # the daily limit ends at its midnight
_SHORT, _BAD_KEY = 60, 3600
_END = object()


def rest_seconds(exc: errors.APIError, now: float) -> float | None:
    """How long the key is no use; None if the error is not about the key."""
    if exc.code == 429:
        if gemini_errors.limit(exc) != "day":
            return _SHORT
        today = datetime.fromtimestamp(now, _QUOTA_ZONE)
        midnight = datetime.combine(
            today.date() + timedelta(days=1), datetime.min.time(), _QUOTA_ZONE)
        return midnight.timestamp() - now
    if exc.code in (401, 403) or "API_KEY_INVALID" in str(exc.details):
        return _BAD_KEY
    return None


class _Attempts:
    """The clients to try for one call, and what to raise if none works."""

    def __init__(self, clients: list[tuple[str, str, Any]], model: str):
        by_key = {key: client for _, key, client in clients}
        pairs = [(setting, key) for setting, key, _ in clients]
        self._model = model
        self._left = [(s, k, by_key[k]) for s, k in api_keys.in_order(pairs, model)]
        self._errors: list[errors.APIError] = []

    def __iter__(self):
        for self._setting, self._key, client in self._left:
            yield client
        # A limit is worth more to the caller than a wrong spare key.
        raise next((e for e in self._errors if e.code == 429), self._errors[0])

    def refused(self, exc: errors.APIError) -> None:
        """Rest the key and go on, or raise an error that is not about the key."""
        seconds = rest_seconds(exc, time.time())
        if seconds is None:
            raise exc
        self._errors.append(exc)
        api_keys.rest(self._setting, self._key, seconds, gemini_errors.describe(exc), self._model)


async def _joined(first: Any, stream: Any):
    try:
        if first is not _END:
            yield first
            async for chunk in stream:
                yield chunk
    finally:
        await stream.aclose()


class _Models:
    def __init__(self, clients):
        self._clients = clients

    def _call(self, method: str, **kwargs):
        attempts = _Attempts(self._clients, kwargs.get("model", ""))
        for client in attempts:
            try:
                return getattr(client.models, method)(**kwargs)
            except errors.APIError as exc:
                attempts.refused(exc)

    def embed_content(self, **kwargs):
        return self._call("embed_content", **kwargs)

    def count_tokens(self, **kwargs):
        return self._call("count_tokens", **kwargs)

    def generate_content(self, **kwargs):
        return self._call("generate_content", **kwargs)

    def generate_content_stream(self, **kwargs):
        attempts = _Attempts(self._clients, kwargs.get("model", ""))
        for client in attempts:
            try:
                stream = iter(client.models.generate_content_stream(**kwargs))
                first = next(stream, _END)
            except errors.APIError as exc:
                attempts.refused(exc)
                continue
            if first is not _END:
                yield first
                yield from stream
            return


class _AsyncModels:
    def __init__(self, clients):
        self._clients = clients

    async def _call(self, method: str, **kwargs):
        attempts = _Attempts(self._clients, kwargs.get("model", ""))
        for client in attempts:
            try:
                return await getattr(client.aio.models, method)(**kwargs)
            except errors.APIError as exc:
                attempts.refused(exc)

    async def embed_content(self, **kwargs):
        return await self._call("embed_content", **kwargs)

    async def count_tokens(self, **kwargs):
        return await self._call("count_tokens", **kwargs)

    async def generate_content_stream(self, **kwargs):
        """Once a chunk has come the key is kept: text shown cannot be taken back."""
        attempts = _Attempts(self._clients, kwargs.get("model", ""))
        for client in attempts:
            try:
                stream = await client.aio.models.generate_content_stream(**kwargs)
                first = await anext(stream, _END)
            except errors.APIError as exc:
                attempts.refused(exc)
                continue
            return _joined(first, stream)


class _Aio:
    def __init__(self, clients):
        self._clients = clients
        self.models = _AsyncModels(clients)

    async def aclose(self) -> None:
        for _, _, client in self._clients:
            await client.aio.aclose()


class SwitchingClient:
    """What the app uses of `genai.Client`, over several keys."""

    def __init__(self, clients: list[tuple[str, str, Any]]):
        self._clients = clients
        self.models = _Models(clients)
        self.aio = _Aio(clients)

    def close(self) -> None:
        for _, _, client in self._clients:
            client.close()


def client(http_options=None):
    """A client for the keys that are set; a plain one if there is only one."""
    clients = [(setting, key, genai.Client(api_key=key, http_options=http_options))
               for setting, key in api_keys.from_env(NAME)]
    if not clients:
        raise RuntimeError(f"Set {NAME}.")
    return clients[0][2] if len(clients) == 1 else SwitchingClient(clients)
