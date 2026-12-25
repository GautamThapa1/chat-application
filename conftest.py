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
    # News is off unless a test turns it on (a developer's .env may set a feed).
    monkeypatch.setenv("NEWS_FEEDS", "")
    # Nothing a test does may reach a developer's real Langfuse project.
    monkeypatch.setenv("TRACING_ENABLED", "0")
    # Chat remembers which users it has seen; each test has a fresh database.
    from backend.chat import local_users

    local_users.forget_cache()


@pytest.fixture(autouse=True)
def _records_in_process(tmp_path_factory, monkeypatch):
    """The web app's records client talks to an in-process records service with its
    own temporary database (the records tests point it elsewhere). The file sits
    outside the test's tmp_path, so a test that reads every file there reads only
    its own (seen on CI: the encrypted file broke a text read)."""
    from backend.llm import ports
    from backend.orchestrator import proposals, records_client
    from backend.orchestrator.llm_ports import RecordsAdapter
    from backend.records import store as records_store
    from tests.proposals_local import LocalBackend
    from tests.records_inprocess import InProcessStub

    folder = tmp_path_factory.mktemp("records")
    monkeypatch.setattr(records_store, "DB_PATH", str(folder / "records-in-process.db"))
    records_client.use(records_client.RecordsClient(InProcessStub()))
    # In production every records call runs inside a turn or card answer that
    # set its identity (llm_ports.turn_identity). Tests drive tools and helpers
    # directly, so with none set the named user is taken in their chat
    # timezone, as chat's old client did; a set identity is still enforced.
    real_metadata = records_client._metadata

    def metadata(user_id):
        from backend.orchestrator.grpc_session import Identity, internal_metadata
        from backend.orchestrator.llm_ports import current_identity

        if user_id is None or current_identity() is not None:
            return real_metadata(user_id)
        from backend.chat import db

        try:
            timezone = db.get_user_timezone(user_id)
        except Exception:
            timezone = "UTC"
        return internal_metadata(Identity(int(user_id), timezone).user_id, timezone)

    monkeypatch.setattr(records_client, "_metadata", metadata)
    ports.set_default_records(RecordsAdapter())
    # Notes, memories and tasks live in records (plan 2b); the rest in chat.
    from tests.records_data import LocalData

    ports.set_default(LocalData())
    proposals.use(LocalBackend())
    yield
    proposals.use(None)
    records_client.use(None)
