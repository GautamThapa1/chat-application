"""How long each step of a piece of work took, and how it went: the recorder that
the web app and the services share.

Work inside `recording(...)` is measured; anywhere else every call here does
nothing. A step is a name, a time and a few allowed values, never what a user
wrote: a name or value that could be text is dropped, not kept.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

# "1" in a call's metadata asks how long the steps of its handler took; the
# answer comes back under the same key, in the reply's trailing metadata.
STEPS_KEY = "x-steps"
MAX_SPANS = 200
MAX_STEPS = 30  # a service's answer about one call
MAX_STEPS_BYTES = 2000  # gRPC metadata is meant to be small
QUICK_SECONDS = 0.01  # a service's shorter steps say little; the call itself shows
JOIN_FROM = 3  # this many steps of one name beside each other become one

ATTRIBUTES = frozenset((
    "agent", "model", "tokens_in", "tokens_out", "tokens_cached", "tokens_thinking",
    "finish", "call", "first_ms", "count",
    "total_ms", "mode", "outcome", "tools_run", "model_calls", "dropped_spans", "log_trace"))
SCORES = frozenset(("reply_not_empty", "tool_errors", "memory_check", "web_outcome",
                    "web_problems", "documents_found"))
# No spaces, so no sentence fits: codes, ids and names from our own code do.
_CODE = re.compile(r"[A-Za-z0-9_.:/-]{1,64}")


def _is_code(value) -> bool:
    return isinstance(value, str) and _CODE.fullmatch(value) is not None


def _allowed(value) -> bool:
    return _is_code(value) or (isinstance(value, (int, float)) and math.isfinite(value))


class Span:
    def __init__(self, recording: "Recording", id: int, parent: int | None, name: str,
                 kind: str, start: float) -> None:
        self._recording = recording
        self.id, self.parent, self.kind = id, parent, kind
        self.name = name if _is_code(name) else "unknown"
        self.start, self.end = start, None
        self.ok = True
        self.attrs: dict = {}

    def set(self, **attrs) -> None:
        """Keep these values, also after `finish`, until the recording closes."""
        if not self._recording.closed:
            self.attrs.update({name: value for name, value in attrs.items()
                               if name in ATTRIBUTES and _allowed(value)})

    def finish(self, ok: bool = True) -> None:
        if self.end is None:  # the first call wins
            self.end, self.ok = time.monotonic(), ok


class _Nothing:
    """The span of work nobody records."""
    id = None

    def set(self, **attrs) -> None:
        pass

    def finish(self, ok: bool = True) -> None:
        pass


_NOTHING = _Nothing()


class Recording:
    def __init__(self, name: str, kind: str = "span") -> None:
        self._lock = threading.Lock()  # tools add steps from worker threads
        self.wall_start_ns = time.time_ns()
        self.spans: list[Span] = []
        self.scores: dict = {}
        self.dropped = 0
        self.closed = False
        self.add(name, kind, None)

    def add(self, name: str, kind: str, parent: int | None,
            start: float | None = None) -> Span | _Nothing:
        with self._lock:
            if self.closed:
                return _NOTHING
            if len(self.spans) >= MAX_SPANS:
                self.dropped += 1
                return _NOTHING
            span = Span(self, len(self.spans), parent, name, kind,
                        time.monotonic() if start is None else start)
            self.spans.append(span)
            return span

    def close(self, ok: bool) -> None:
        if self.dropped:
            self.spans[0].set(dropped_spans=self.dropped)
        with self._lock:
            self.closed = True
        self.spans[0].finish(ok)
        for span in self.spans:
            span.finish(ok=False)  # still open: it was cut short


# The open recording and the id of the step that new ones belong to.
_here: ContextVar[tuple[Recording, int] | None] = ContextVar("spans", default=None)


@contextmanager
def _inside(recording: Recording, span_id: int) -> Iterator[None]:
    token = _here.set((recording, span_id))
    try:
        yield
    finally:
        try:
            _here.reset(token)
        except ValueError:  # closed from another context: nothing to restore
            pass


@contextmanager
def recording(name: str, kind: str = "span") -> Iterator[Recording]:
    """Record the steps of the work inside, under one root step."""
    found, ok = Recording(name, kind), False
    try:
        with _inside(found, 0):
            yield found
        ok = True
    finally:
        found.close(ok)


def current() -> Recording | None:
    here = _here.get()
    return here[0] if here is not None and not here[0].closed else None


def begin(name: str, kind: str = "span", **attrs) -> Span | _Nothing:
    """Start a step, which must be finished. Later steps do not go under it, so a
    generator may use this: it shares its context with whoever reads it."""
    here = _here.get()
    if here is None:
        return _NOTHING
    span = here[0].add(name, kind, here[1])
    span.set(**attrs)
    return span


@contextmanager
def step(name: str, kind: str = "span", **attrs) -> Iterator[Span | _Nothing]:
    """A step around the work inside, whose own steps go under it."""
    span, ok = begin(name, kind, **attrs), False
    try:
        if span is _NOTHING:
            yield span
        else:
            with _inside(_here.get()[0], span.id):
                yield span
        ok = True
    finally:
        span.finish(ok)


@contextmanager
def aside() -> Iterator[None]:
    """Work started inside is not part of the recording: it goes on after it."""
    token = _here.set(None)
    try:
        yield
    finally:
        _here.reset(token)


def score(name: str, value: str | int | float | bool) -> None:
    """How one check of this work went."""
    found = current()
    if found is not None and name in SCORES and _allowed(value):
        found.scores[name] = value


def joined(spans: list[Span], kinds: frozenset[str] | None = None) -> list[Span]:
    """The steps with repeated ones as one: `JOIN_FROM` or more of the same name
    beside each other (only of these kinds, if given), when all went well. The
    one kept stands for them all, and what was inside them is left out."""
    groups: dict[tuple, list[Span]] = {}
    for span in spans:
        if span.parent is not None and span.ok and (kinds is None or span.kind in kinds):
            groups.setdefault((span.parent, span.name, span.kind), []).append(span)
    first, gone = {}, set()
    for group in groups.values():
        if len(group) >= JOIN_FROM:
            first[group[0].id] = group
            gone.update(span.id for span in group)
    kept = []
    for span in spans:  # a parent always comes before its steps
        if span.parent in gone:
            gone.add(span.id)
        elif span.id in first:
            group = first[span.id]
            one = Span(span._recording, span.id, span.parent, span.name, span.kind, span.start)
            # As long as the work, not up to the last call: quick calls all through
            # a slow turn would look like its slowest step.
            took = sum(each.end - each.start for each in group)
            one.end = min(one.start + took, max(each.end for each in group))
            one.attrs = {"count": len(group), "total_ms": round(took * 1000)}
            kept.append(one)
        elif span.id not in gone:
            kept.append(span)
    return kept


def encode(recording: Recording) -> str:
    """A closed recording as short ASCII JSON, for gRPC metadata:
    [[name, index of its parent, start ms, ms, ok, how many (if joined)], ...]"""
    kept = joined(recording.spans)[:MAX_STEPS]
    index = {span.id: at for at, span in enumerate(kept)}
    zero = recording.spans[0].start
    rows = [[span.name, index.get(span.parent), round((span.start - zero) * 1000, 1),
             round((span.end - span.start) * 1000, 1), span.ok,
             *([span.attrs["count"]] if "count" in span.attrs else [])] for span in kept]
    while len(text := json.dumps(rows, separators=(",", ":"))) > MAX_STEPS_BYTES:
        rows.pop()
    return text


def _rows(encoded: str) -> list[tuple]:
    """What `encode` wrote, checked; empty if it is anything else."""
    if not encoded or len(encoded) > MAX_STEPS_BYTES:
        return []
    try:
        rows = json.loads(encoded)
        found = []
        for at, (name, parent, start, ms, ok, *count) in enumerate(rows):
            if (at == 0) != (parent is None) or (at and not (type(parent) is int
                                                             and 0 <= parent < at)):
                return []
            start, ms = float(start), float(ms)
            if not (math.isfinite(start) and math.isfinite(ms)) or start < 0 or ms < 0:
                return []
            found.append((name, parent, start / 1000, ms / 1000, ok is True, count[:1]))
        return found[:MAX_STEPS]
    except (ValueError, TypeError, OverflowError, RecursionError):
        return []


def attach(parent: Span | _Nothing, encoded: str) -> None:
    """Put a service's steps under the call that asked for them. The two clocks
    are never compared: its work is placed in the middle of the call. Quick steps
    that went well are left out, so they take no room from the rest of the turn."""
    if parent is _NOTHING:
        return
    rows = _rows(encoded)
    if not rows:
        return
    spent = (parent.end or time.monotonic()) - parent.start
    zero = parent.start + max(0.0, (spent - rows[0][3]) / 2)
    ids: list[int | None] = []
    for name, above, start, seconds, ok, count in rows:
        under = parent.id if above is None else ids[above]
        if ok and seconds < QUICK_SECONDS:
            ids.append(under)  # what is kept inside it goes under the step above
            continue
        span = (_NOTHING if under is None
                else parent._recording.add(name, "service", under, zero + start))
        ids.append(span.id)
        if span is not _NOTHING:
            span.end, span.ok = span.start + seconds, ok
            if count:
                span.set(count=count[0])
