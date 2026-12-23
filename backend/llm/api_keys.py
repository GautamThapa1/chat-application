"""Spare API keys: NAME, then NAME1 and NAME2, used when one is refused.

A refused key rests until its limit should be over, so it is not asked again
at every call. Kept in memory: a restart forgets it. Keys are never logged,
only the names of their settings.
"""

from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

SUFFIXES = ("", "1", "2")
_rests: dict[tuple[str, str], float] = {}  # (key, what it is limited for) -> until
_lock = threading.Lock()


def from_env(name: str) -> list[tuple[str, str]]:
    """The (setting, key) pairs that are set, each key once."""
    found: dict[str, str] = {}
    for suffix in SUFFIXES:
        key = os.getenv(name + suffix, "").strip()
        if key:
            found.setdefault(key, name + suffix)
    return [(setting, key) for key, setting in found.items()]


def in_order(keys: list[tuple[str, str]], scope: str = "") -> list[tuple[str, str]]:
    """The keys to try: those not resting; if all are, the one free soonest."""
    now = time.time()
    with _lock:
        until = {key: _rests.get((key, scope), 0) for _, key in keys}
    awake = [pair for pair in keys if until[pair[1]] <= now]
    return awake or sorted(keys, key=lambda pair: until[pair[1]])[:1]


def rest(setting: str, key: str, seconds: float, why: str, scope: str = "") -> None:
    with _lock:
        _rests[(key, scope)] = time.time() + seconds
    logger.warning("%s refused (%s): resting %d s", setting, why, seconds)


def forget_rests() -> None:
    with _lock:
        _rests.clear()
