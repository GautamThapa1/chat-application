"""Recording Gemini's answers and playing them back, with a fake Gemini."""

import asyncio
import json
import time

import pytest
from google.genai import types

from backend.llm.embeddings import QUERY_TASK_TYPE, embed_text
from scripts import replay


def _chunk(*parts):
    return types.GenerateContentResponse(
        response_id="abc", candidates=[types.Candidate(
            content=types.Content(role="model", parts=list(parts)))])


CHUNKS = [
    _chunk(types.Part(text="One moment.")),
    _chunk(types.Part(function_call=types.FunctionCall(name="save_note", args={"title": "Wifi"}),
                      thought_signature=b"signed-by-gemini")),
]


class Fake:
    """A sync Gemini client: every call streams CHUNKS; vectors depend on the text."""

    def __init__(self):
        self.models, self.calls = self, 0

    def generate_content_stream(self, **_):
        self.calls += 1
        yield from CHUNKS

    def count_tokens(self, **_):
        raise AssertionError("recordings never count tokens")

    def embed_content(self, *, model, contents, config):
        self.calls += 1
        return types.EmbedContentResponse(embeddings=[
            types.ContentEmbedding(values=[float(len(contents)), 1.0] + [0.0] * 766)])


def ask(client, system="Be kind.", text="hello"):
    async def collect():
        stream = await client.aio.models.generate_content_stream(
            model="m", contents=[types.Content(role="user", parts=[types.Part(text=text)])],
            config=types.GenerateContentConfig(system_instruction=system))
        return [chunk async for chunk in stream]

    return asyncio.run(collect())


def recorded(times=1):
    recorder = replay.Recorder(Fake())
    for _ in range(times):
        ask(recorder)
    return json.loads(json.dumps(recorder.calls))


def test_a_recorded_stream_plays_back_the_same():
    calls = recorded()
    assert "thought_signature" not in json.dumps(calls)
    player = replay.Player(calls, {})
    first, second = ask(player)
    assert first.candidates[0].content.parts[0].text == "One moment."
    call = second.candidates[0].content.parts[0].function_call
    assert (call.name, call.args) == ("save_note", {"title": "Wifi"})
    assert player.stale is False and player.unused() == 0


def test_a_changed_request_is_stale_but_still_answered():
    player = replay.Player(recorded(), {})
    assert len(ask(player, system="Be brief.")) == 2
    assert player.stale is True and player.changed_call == 1


def test_a_later_call_with_other_contents_is_changed_but_not_stale():
    # Our code answered a tool call differently: that must not excuse a failure.
    player = replay.Player(recorded(times=2), {})
    ask(player)
    ask(player, text="the tool failed")
    assert player.stale is False and player.changed_call == 2
    player = replay.Player(recorded(times=2), {})
    ask(player)
    ask(player, system="Be brief.")
    assert player.stale is True


def test_a_changed_first_message_is_stale():
    player = replay.Player(recorded(), {})
    ask(player, text="another question")
    assert player.stale is True


def test_random_ids_and_clock_times_do_not_make_a_request_stale():
    def contents(token, when):
        return [types.Content(role="user", parts=[types.Part(text=f"draft {token} at {when}")])]

    config = types.GenerateContentConfig()
    one = replay.request_hash(contents("9f86d081884c7d65", "2026-12-22 07:00:12"), config)
    two = replay.request_hash(contents("60303ae22b998861", "2027-01-02T09:10:11"), config)
    other = replay.request_hash(contents("9f86d081884c7d65", "2026-12-23"), config)
    assert one == two
    assert other["contents"] != one["contents"] and other["prompt"] == one["prompt"]


def test_an_extra_call_has_no_recording():
    player = replay.Player(recorded(), {})
    ask(player)
    with pytest.raises(replay.NoRecording):
        ask(player)


def test_a_call_too_few_is_counted():
    player = replay.Player(recorded(times=2), {})
    ask(player)
    assert player.unused() == 1


def test_a_failed_call_is_not_recorded():
    class Broken(Fake):
        def generate_content_stream(self, **_):
            yield CHUNKS[0]
            raise ConnectionError

    recorder = replay.Recorder(Broken())
    with pytest.raises(ConnectionError):
        ask(recorder)
    assert recorder.calls == []


def test_embeddings_are_found_by_text_not_order():
    recorder = replay.Recorder(Fake())
    short, long = (embed_text(recorder, t, task_type=QUERY_TASK_TYPE, model="e")
                   for t in ("tea", "a longer question"))
    player = replay.Player([], json.loads(json.dumps(recorder.vectors)))
    again = lambda t: embed_text(player, t, task_type=QUERY_TASK_TYPE, model="e")  # noqa: E731
    assert again("a longer question") == pytest.approx(long)
    assert again("tea") == pytest.approx(short)
    with pytest.raises(replay.NoRecording):
        again("something else")


def test_the_clock_stands_still():
    moving = time.monotonic()
    with replay.at(1_790_000_000):
        assert int(time.time()) == 1_790_000_000
        assert asyncio.run(asyncio.to_thread(time.time)) == time.time()
        time.sleep(0.01)
        assert int(time.time()) == 1_790_000_000
        assert time.monotonic() > moving
    assert time.time() > 1_790_000_001 or time.time() < 1_789_999_999
