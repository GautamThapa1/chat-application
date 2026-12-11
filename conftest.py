"""Shared test setup for tests/, backend/chat/test_*.py and backend/llm/test_*.py."""

import pytest

# Chat's data and checkpoints, registered as the LLM library's defaults, as the
# chat service does at startup: tests call library code directly too.
import backend.chat.llm_data  # noqa: F401


@pytest.fixture(autouse=True)
def _default_agent_settings(monkeypatch):
    # db.py loads the developer's .env on every connection without overriding
    # variables already set, so pin agent settings here: a local .env must not
    # change how tests run. Tests that need other values set them themselves.
    monkeypatch.setenv("AGENT_CHECKPOINTS", "0")
    # Services trust only this token; every test process uses the same one.
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token")
    # Chat remembers which users it has seen; each test has a fresh database.
    from backend.chat import local_users

    local_users.forget_cache()
