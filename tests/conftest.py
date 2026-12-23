import pytest


@pytest.fixture(autouse=True)
def _no_spare_api_keys(monkeypatch):
    """A developer's .env may hold spare keys (a database connection loads it):
    tests see none, and no key rests because an earlier test had it refused."""
    from backend.llm import api_keys

    for name in ("GEMINI_API_KEY", "TAVILY_API_KEY"):
        for suffix in api_keys.SUFFIXES[1:]:
            monkeypatch.setenv(name + suffix, "")
    api_keys.forget_rests()
