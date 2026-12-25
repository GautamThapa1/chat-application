"""Sends each chat turn to Langfuse: its steps as a trace, its checks as scores.

A finished turn goes on a short queue and one thread sends the queue in batches.
A turn never waits for that: when the queue is full, or Langfuse refuses or does
not answer, turns are dropped and counted, never sent again.

What is sent is what `spans.py` lets a step hold: names, times, counts and codes.
The conversation's id is sent as a keyed hash.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import ipaddress
import json
import logging
import os
import queue
import secrets
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from urllib.parse import urlsplit

from shared_common.common import spans

logger = logging.getLogger(__name__)

TRACES_PATH = "/api/public/otel/v1/traces"
SCORES_PATH = "/api/public/scores"
BATCH = 10
MAX_BODY_BYTES = 4_000_000  # Langfuse takes 5 MB
TIMEOUT_SECONDS = 10
_SETTINGS = ("LANGFUSE_HOST", "LANGFUSE_SECRET_KEY", "LANGFUSE_PROJECT_ID")
_OBSERVATION_TYPES = ("generation", "tool", "agent")
_ATTRIBUTE_NAMES = {
    "model": "langfuse.observation.model.name",
}
_TOKENS = ("tokens_in", "tokens_cached", "tokens_out", "tokens_thinking")
_TRACE_METADATA = ("mode", "outcome", "log_trace")  # on every span, to filter by

Turn = tuple[str, str, spans.Recording]  # trace id, session, what was recorded


def _attribute(key: str, value) -> dict:
    if isinstance(value, bool):
        kind = {"boolValue": value}
    elif isinstance(value, int):
        kind = {"intValue": str(value)}  # 64-bit numbers are text in OTLP JSON
    elif isinstance(value, float):
        kind = {"doubleValue": value}
    else:
        kind = {"stringValue": value}
    return {"key": key, "value": kind}


def _usage(attrs: dict) -> str:
    """A call's tokens in the groups Langfuse prices, each token in one of them."""
    sent, cached, answered, thinking = (attrs.get(name, 0) for name in _TOKENS)
    groups = {"input": sent - cached, "input_cached_tokens": cached,
              "output": answered - thinking, "output_reasoning_tokens": thinking}
    return json.dumps({name: count for name, count in groups.items()
                       if count or name in ("input", "output")})


def _spans_of(trace_id: str, session: str, rec: spans.Recording) -> Iterator[dict]:
    root = rec.spans[0]
    shared = {"langfuse.session.id": session, "langfuse.trace.name": root.name}
    shared.update({f"langfuse.trace.metadata.{name}": root.attrs[name]
                   for name in _TRACE_METADATA if name in root.attrs})

    def span_id(number: int) -> str:
        return f"{trace_id[:8]}{number + 1:08x}"

    def wall(moment: float) -> int:
        return rec.wall_start_ns + int((moment - root.start) * 1e9)

    for span in spans.joined(rec.spans, frozenset(("rpc",))):
        found = {**shared, "langfuse.observation.type":
                 span.kind if span.kind in _OBSERVATION_TYPES else "span"}
        if "tokens_in" in span.attrs:
            found["langfuse.observation.usage_details"] = _usage(span.attrs)
        for name, value in span.attrs.items():
            if name in _TOKENS:
                continue
            if name == "first_ms" and span.kind == "generation":
                first = datetime.fromtimestamp(
                    (wall(span.start) + value * 1_000_000) / 1e9, timezone.utc)
                found["langfuse.observation.completion_start_time"] = (
                    first.isoformat(timespec="milliseconds").replace("+00:00", "Z"))
            else:
                found[_ATTRIBUTE_NAMES.get(name, f"langfuse.observation.metadata.{name}")] = value
        yield {
            "traceId": trace_id, "spanId": span_id(span.id),
            **({} if span.parent is None else {"parentSpanId": span_id(span.parent)}),
            "name": span.name, "kind": 1,
            "startTimeUnixNano": str(wall(span.start)), "endTimeUnixNano": str(wall(span.end)),
            "attributes": [_attribute(key, value) for key, value in found.items()],
            "status": {} if span.ok else {"code": 2},
        }


def otlp(turns: list[Turn]) -> dict:
    """The turns as one OpenTelemetry request."""
    return {"resourceSpans": [{
        "resource": {"attributes": [_attribute("service.name", "luma-web")]},
        "scopeSpans": [{"scope": {"name": "luma"},
                        "spans": [span for turn in turns for span in _spans_of(*turn)]}],
    }]}


def scores(trace_id: str, rec: spans.Recording) -> list[dict]:
    def typed(value):
        if isinstance(value, bool):
            return int(value), "BOOLEAN"
        return value, "CATEGORICAL" if isinstance(value, str) else "NUMERIC"

    found = []
    for name, value in rec.scores.items():
        sent, kind = typed(value)
        found.append({"id": f"{trace_id}-{name}", "traceId": trace_id, "name": name,
                      "value": sent, "dataType": kind})
    return found


def retry_after(header: str | None) -> int:
    """The seconds a refusal asks for, within a minute."""
    try:
        return max(1, min(60, int(header or "")))
    except ValueError:
        return 30


class Tracer:
    def __init__(self, host: str, secret_key: str, project_id: str, *,
                 interval: float = 5, size: int = 200) -> None:
        self._url = urlsplit(host.rstrip("/"))
        self._key = secret_key.encode()
        self._headers = {
            "Authorization": f"Bearer {secret_key}", "langfuse-project-id": project_id,
            "Content-Type": "application/json", "x-langfuse-ingestion-version": "4"}
        self._interval = interval
        self._queue: queue.Queue[Turn] = queue.Queue(maxsize=size)
        self._stopping = threading.Event()
        self._lock = threading.Lock()  # both sides count what is dropped
        self._thread: threading.Thread | None = None
        self._wait = 0  # seconds Langfuse asked for, read and set by the thread
        self.dropped = 0

    @property
    def waiting(self) -> int:
        return self._queue.qsize()

    @contextmanager
    def turn(self, conversation_id: int, name: str = "chat_turn") -> Iterator[spans.Recording]:
        """Record the work inside as one trace, and queue it when it ends."""
        session = hmac.new(self._key, str(int(conversation_id)).encode(), hashlib.sha256)
        rec = None
        try:
            with spans.recording(name) as rec:
                yield rec
        finally:
            if rec is not None:
                try:
                    self._queue.put_nowait(
                        (secrets.token_hex(16), f"c_{session.hexdigest()[:16]}", rec))
                except queue.Full:
                    self._drop(1)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="tracing", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5) -> None:
        """Send what is queued, for at most `timeout` seconds."""
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _drop(self, count: int) -> None:
        with self._lock:
            self.dropped += count

    def _pause(self, seconds: float) -> None:
        self._stopping.wait(seconds)

    def _run(self) -> None:
        last = False
        while not last:
            last = self._stopping.wait(self._interval)
            while batch := self._batch():
                self._send(batch)
                if self._wait:
                    self._pause(self._wait)
                    self._wait = 0

    def _batch(self) -> list[Turn]:
        batch: list[Turn] = []
        while len(batch) < BATCH:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _send(self, turns: list[Turn]) -> None:
        try:
            body = json.dumps(otlp(turns), separators=(",", ":")).encode()
            if len(body) > MAX_BODY_BYTES and len(turns) > 1:
                half = len(turns) // 2
                self._send(turns[:half])
                self._send(turns[half:])
                return
            checks = [score for trace_id, _, rec in turns for score in scores(trace_id, rec)]
            if self._post(TRACES_PATH, body):
                if checks:
                    self._post(SCORES_PATH, json.dumps(checks, separators=(",", ":")).encode())
                return
        except Exception as exc:  # the thread must outlive any one batch
            logger.warning("Could not send traces (%s); dropped %d turns so far.",
                           type(exc).__name__, self.dropped + len(turns))
        self._drop(len(turns))

    def _post(self, path: str, body: bytes) -> bool:
        """Whether Langfuse took it. A 429 says how long to wait."""
        kind = (http.client.HTTPSConnection if self._url.scheme == "https"
                else http.client.HTTPConnection)
        connection = kind(self._url.hostname, self._url.port, timeout=TIMEOUT_SECONDS)
        try:
            connection.request("POST", self._url.path + path, body, self._headers)
            response = connection.getresponse()
            status, wait = response.status, response.getheader("Retry-After")
        finally:
            connection.close()
        if 200 <= status < 300:
            return True
        logger.warning("Langfuse refused %s: HTTP %d.",
                       "scores" if path == SCORES_PATH else "traces", status)
        if status == 429:
            self._wait = retry_after(wait)
        return False


def _host_allowed(host: str) -> bool:
    """HTTPS, or plain HTTP to this computer or a private address: the key and
    the traces must not cross the internet unencrypted."""
    try:
        url = urlsplit(host)
        url.port  # raises on a bad one
    except ValueError:
        return False
    if not url.hostname or url.username is not None:
        return False
    if url.scheme != "http":
        return url.scheme == "https"
    if url.hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(url.hostname).is_private
    except ValueError:
        return False


def from_env() -> Tracer | None:
    """The tracer the settings ask for; None when tracing is off or cannot work."""
    if os.getenv("TRACING_ENABLED", "0").strip() != "1":
        return None
    host, key, project = values = [os.getenv(name, "").strip() for name in _SETTINGS]
    missing = [name for name, value in zip(_SETTINGS, values) if not value]
    if missing:
        logger.warning("Tracing is off: %s not set.", ", ".join(missing))
        return None
    if not _host_allowed(host):
        logger.warning("Tracing is off: LANGFUSE_HOST must be an https:// address.")
        return None
    return Tracer(host, key, project)
