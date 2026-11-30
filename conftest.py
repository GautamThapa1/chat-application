"""Shared test setup for tests/ and backend/service/test_*.py."""

import pytest


@pytest.fixture(autouse=True)
def _default_agent_settings(monkeypatch):
    # db.py loads the developer's .env on every connection without overriding
    # variables already set, so pin agent settings here: a local .env must not
    # change how tests run. Tests that need other values set them themselves.
    monkeypatch.setenv("AGENT_MODE", "single")
    monkeypatch.setenv("AGENT_CHECKPOINTS", "0")
