"""Spare Gemini and Tavily keys take over when one is refused."""

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors

from backend.llm import api_keys, gemini_keys, web_search

PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    api_keys.forget_rests()
    for name in ("GEMINI_API_KEY", "TAVILY_API_KEY"):
        for suffix in ("", "1", "2"):
            monkeypatch.setenv(name + suffix, "")
    monkeypatch.setenv("GEMINI_API_KEY", "g-zero")
    monkeypatch.setenv("GEMINI_API_KEY1", "g-one")
    monkeypatch.setenv("GEMINI_API_KEY2", "g-two")
    monkeypatch.setenv("TAVILY_API_KEY", "t-zero")
    monkeypatch.setenv("TAVILY_API_KEY1", "t-one")
    yield
    api_keys.forget_rests()


def limit(quota=PER_DAY, code=429):
    return errors.ClientError(code, {"error": {"code": code, "message": "SECRET", "details": [
        {"violations": [{"quotaId": quota}]}]}})


class Fake:
    """A genai client whose calls give `outcomes[key]`: an error or a text."""
    outcomes, calls = {}, []

    def __init__(self, api_key, http_options=None):
        self.key = api_key
        self.models = SimpleNamespace(
            embed_content=self.answer, count_tokens=self.answer,
            generate_content_stream=lambda **k: iter([self.answer(**k)]))
        self.aio = SimpleNamespace(models=SimpleNamespace(
            count_tokens=self.later, generate_content_stream=self.stream))

    def answer(self, *, model="m", **_):
        self.calls.append((self.key, model))
        found = self.outcomes.get((self.key, model), self.outcomes.get(self.key, self.key))
        if isinstance(found, Exception):
            raise found
        return found

    async def later(self, **kwargs):
        return self.answer(**kwargs)

    async def stream(self, **kwargs):
        async def chunks():
            yield self.answer(**kwargs)  # the error comes with the first chunk
            yield "end"
        return chunks()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(gemini_keys.genai, "Client", Fake)
    Fake.outcomes, Fake.calls = {}, []
    return gemini_keys.client()


def stream(client, model="m"):
    async def read():
        found = await client.aio.models.generate_content_stream(model=model, contents=[])
        return [chunk async for chunk in found]
    return asyncio.run(read())


def test_the_first_key_is_used_while_it_works(client):
    assert stream(client) == ["g-zero", "end"] and Fake.calls == [("g-zero", "m")]


def test_a_limited_key_hands_over_and_rests(client, caplog):
    Fake.outcomes = {"g-zero": limit(), "g-one": limit()}
    with caplog.at_level(logging.INFO):
        assert stream(client) == ["g-two", "end"]
    assert stream(client) == ["g-two", "end"]
    assert [key for key, _ in Fake.calls] == ["g-zero", "g-one", "g-two", "g-two"]
    assert "GEMINI_API_KEY1" in caplog.text
    assert not any(secret in caplog.text for secret in ("g-zero", "g-one", "g-two", "SECRET"))


def test_a_limit_is_per_model(client):
    Fake.outcomes = {("g-zero", "m"): limit()}
    stream(client)
    assert client.models.embed_content(model="embed") == "g-zero"


def test_every_other_call_switches_too(client):
    Fake.outcomes = {"g-zero": limit()}
    assert client.models.embed_content(model="a") == "g-one"
    assert client.models.count_tokens(model="b") == "g-one"
    assert asyncio.run(client.aio.models.count_tokens(model="c")) == "g-one"
    assert list(client.models.generate_content_stream(model="d")) == ["g-one"]


def test_all_keys_limited_raises_the_limit_and_then_asks_one_key(client):
    Fake.outcomes = {"g-zero": limit(), "g-one": limit(), "g-two": limit("", 403)}
    with pytest.raises(errors.ClientError) as raised:
        stream(client)
    assert raised.value.code == 429  # shown as "busy", not as a wrong spare key
    Fake.calls.clear()
    with pytest.raises(errors.ClientError):
        stream(client)
    assert len(Fake.calls) == 1


def test_other_errors_do_not_switch(client):
    Fake.outcomes = {"g-zero": errors.ServerError(503, {"error": {"message": "x"}})}
    with pytest.raises(errors.ServerError):
        stream(client)
    assert len(Fake.calls) == 1


def test_a_day_limit_rests_until_midnight_pacific():
    now = datetime(2026, 12, 23, 7, 0, tzinfo=timezone.utc).timestamp()  # 23:00 PST
    assert gemini_keys.rest_seconds(limit(), now) == 3600
    assert gemini_keys.rest_seconds(limit("PerMinute"), now) == 60
    assert gemini_keys.rest_seconds(limit("", 400), now) is None


def test_one_key_or_the_same_key_twice_needs_no_switching(monkeypatch):
    monkeypatch.setattr(gemini_keys.genai, "Client", Fake)
    monkeypatch.setenv("GEMINI_API_KEY1", "g-zero")
    monkeypatch.setenv("GEMINI_API_KEY2", " ")
    assert isinstance(gemini_keys.client(), Fake)


def tavily(statuses, seen):
    def handle(request):
        key = request.headers["Authorization"].removeprefix("Bearer ")
        seen.append(key)
        status = statuses.get(key, 200)
        return httpx.Response(status, json={"results": [
            {"title": "T", "url": "https://a.example/", "content": "c", "raw_content": "page"}]})
    return httpx.MockTransport(handle)


@pytest.mark.parametrize("status", [429, 432, 433, 401])
def test_tavily_switches_when_refused(status):
    seen = []
    transport = tavily({"t-zero": status}, seen)
    found = asyncio.run(web_search.search("q", "t-zero", 5, transport=transport))
    pages = asyncio.run(web_search.extract(["https://a.example/"], "q", "t-zero", transport))
    assert [r.title for r in found] == ["T"] and pages
    assert seen == ["t-zero", "t-one", "t-one"]


def test_tavily_with_every_key_used_up_is_an_error():
    seen = []
    with pytest.raises(web_search.SearchError):
        asyncio.run(web_search.search(
            "q", "t-zero", 5, transport=tavily({"t-zero": 432, "t-one": 432}, seen)))
    assert seen == ["t-zero", "t-one"]
