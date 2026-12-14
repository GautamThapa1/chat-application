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
    # Services trust only this token; every test process uses the same one.
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token")
    # Books are off unless a test turns them on (a developer's .env may say 1).
    monkeypatch.setenv("RECORDS_BOOKS_ENABLED", "0")
    # Chat remembers which users it has seen; each test has a fresh database.
    from backend.chat import local_users

    local_users.forget_cache()


@pytest.fixture(autouse=True)
def _records_in_process(tmp_path, monkeypatch):
    """Chat's records client talks to an in-process records service with its
    own temporary database (the records tests point it elsewhere)."""
    from backend.chat import records_client
    from backend.records import store as records_store
    from tests.records_inprocess import InProcessStub

    monkeypatch.setattr(records_store, "DB_PATH", str(tmp_path / "records-in-process.db"))
    records_client.use(records_client.RecordsClient(InProcessStub()))
    yield
    records_client.use(None)
