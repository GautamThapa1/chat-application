"""The recorder every process shares: steps in a tree, scores, never text."""

import time
import asyncio
import re

import pytest

from shared_common.common import spans


def names(rec):
    return [(s.name, rec.spans[s.parent].name if s.parent is not None else None)
            for s in rec.spans]


def test_steps_nest_and_siblings_do_not():
    async def go():
        with spans.recording("turn") as rec:
            async def one(name):
                with spans.step(name):
                    await asyncio.sleep(0)

            await asyncio.gather(one("a"), one("b"))
            with spans.step("outer"):
                await asyncio.to_thread(lambda: spans.begin("inner").finish())
        return rec

    assert names(asyncio.run(go())) == [
        ("turn", None), ("a", "turn"), ("b", "turn"), ("outer", "turn"), ("inner", "outer")]


def test_a_failed_step_closes_and_gives_the_parent_back():
    with spans.recording("turn") as rec:
        with pytest.raises(ValueError), spans.step("bad"):
            raise ValueError("secret")
        spans.begin("next").finish()
    assert (rec.spans[1].ok, rec.spans[1].end is not None, rec.spans[2].parent) == (False, True, 0)


def test_spans_left_open_end_with_the_recording_as_failed():
    with spans.recording("turn") as rec:
        spans.begin("cut")
    assert rec.closed and rec.spans[1].end is not None and rec.spans[1].ok is False
    assert rec.spans[0].ok is True


def test_the_first_finish_wins_and_values_may_follow_it():
    with spans.recording("turn") as rec:
        call = spans.begin("call", "generation")
        call.finish(ok=False)
        call.finish()
        call.set(agent="notes")
    call.set(agent="late")
    assert rec.spans[1].ok is False and rec.spans[1].attrs == {"agent": "notes"}


def test_two_recordings_at_once_never_mix():
    async def turn(name):
        with spans.recording(name) as rec:
            for _ in range(20):
                with spans.step(f"{name}_step"):
                    await asyncio.sleep(0)
        return {s.name for s in rec.spans}

    async def go():
        return await asyncio.gather(turn("a"), turn("b"))

    assert asyncio.run(go()) == [{"a", "a_step"}, {"b", "b_step"}]


@pytest.mark.parametrize("value", ["two words", "x" * 65, "नोट", "line\n", None, ["a"], {"a": 1},
                                   float("nan")])
def test_values_that_could_be_text_are_dropped(value):
    with spans.recording("turn") as rec:
        rec.spans[0].set(finish=value, title="Lease")  # `title` is not an allowed name
        spans.score("memory_check", value)
        spans.score("made_up", 1)
    assert rec.spans[0].attrs == {} and rec.scores == {}


def test_allowed_values_and_scores_are_kept():
    with spans.recording("turn") as rec:
        rec.spans[0].set(mode="message", tokens_in=3)
        spans.score("memory_check", "ok")
        spans.score("reply_not_empty", True)
    assert rec.spans[0].attrs == {"mode": "message", "tokens_in": 3}
    assert rec.scores == {"memory_check": "ok", "reply_not_empty": True}


def test_a_span_with_a_made_up_name_is_called_unknown():
    with spans.recording("turn") as rec:
        spans.begin("delete my notes please").finish()
    assert rec.spans[1].name == "unknown"


def test_a_long_turn_is_cut_and_counted():
    with spans.recording("turn") as rec:
        for _ in range(250):
            spans.begin("x").finish()
    assert (len(rec.spans), rec.dropped) == (200, 51)
    assert rec.spans[0].attrs["dropped_spans"] == 51


def test_nothing_is_recorded_when_off_or_after_the_end():
    spans.begin("x").finish()
    spans.score("tool_errors", 1)
    with spans.recording("turn") as rec:
        pass
    assert spans.current() is None and len(rec.spans) == 1


def test_work_that_outlives_the_recording_adds_nothing():
    async def go():
        gate = asyncio.Event()

        async def late():
            await gate.wait()
            with spans.step("late"):
                spans.score("tool_errors", 1)

        with spans.recording("turn") as rec:
            task = asyncio.create_task(late())
            await asyncio.sleep(0)
        gate.set()
        await task
        return rec

    rec = asyncio.run(go())
    assert names(rec) == [("turn", None)] and rec.scores == {}


def test_a_recording_closed_from_another_context_does_not_raise():
    async def generator():
        with spans.recording("turn") as rec:
            yield rec

    async def go():
        source = generator()
        rec = await asyncio.create_task(anext(source))
        await source.aclose()
        return rec

    assert asyncio.run(go()).closed


def test_service_steps_come_back_under_the_call(monkeypatch):
    monkeypatch.setattr(spans, "QUICK_SECONDS", 0)
    with spans.recording("SearchDocuments") as service:
        with spans.step("embed"):
            pass
    text = spans.encode(service)
    assert text.isascii() and len(text) <= 2000
    with spans.recording("turn") as rec:
        call = spans.begin("rag.SearchDocuments", "rpc")
        spans.attach(call, text)
        call.finish()
    assert names(rec) == [
        ("turn", None), ("rag.SearchDocuments", "turn"),
        ("SearchDocuments", "rag.SearchDocuments"), ("embed", "SearchDocuments")]


def test_repeated_steps_travel_as_one_and_many_stay_small(monkeypatch):
    monkeypatch.setattr(spans, "QUICK_SECONDS", 0)
    with spans.recording("Work") as service:
        for _ in range(5):
            spans.begin("open_db").finish()
        for n in range(100):
            spans.begin(f"{'long_name_' * 5}{n}").finish()
    text = spans.encode(service)
    assert len(text) <= 2000
    with spans.recording("turn") as rec:
        spans.attach(rec.spans[0], text)
    assert len(rec.spans) <= 1 + 30
    assert [s.attrs["count"] for s in rec.spans if s.name == "open_db"] == [5]


@pytest.mark.parametrize("bad", ["", "{", "[]", "7", '[["a",5,0,1,true]]', "[" * 5000,
                                 '[["a b",null,0,1,true]]', '[["a",null,0,"x",true]]',
                                 '[["a",null,0,1e999,true]]', '[["a",null]]', '[7]'])
def test_bad_steps_are_ignored_or_cleaned(bad):
    with spans.recording("turn") as rec:
        spans.attach(rec.spans[0], bad)
    assert all(re.fullmatch(r"[A-Za-z0-9_.:/-]{1,64}", s.name) for s in rec.spans)
    assert all(s.end >= s.start for s in rec.spans)


def test_work_set_aside_is_not_part_of_the_recording():
    with spans.recording("turn") as rec:
        with spans.aside():
            assert spans.current() is None
            with spans.step("later"):
                pass
        with spans.step("now"):
            pass
    assert [s.name for s in rec.spans] == ["turn", "now"]


def test_quick_steps_of_a_service_take_no_room():
    """The longest turns must not lose their end to steps nobody is shown."""
    answer = '[["Find",null,0,4,true],["open_db",0,1,2,true],["check",1,1,1,false]]'
    with spans.recording("turn") as rec:
        for _ in range(150):
            call = spans.begin("chat.Find", "rpc")
            call.finish()
            spans.attach(call, answer.replace(',["check",1,1,1,false]', ""))
        call = spans.begin("chat.Last", "rpc")
        spans.attach(call, answer)
        call.finish()
    assert rec.dropped == 0 and len(rec.spans) == 153
    last = rec.spans[-1]  # a failed step is kept, under the call
    assert (last.name, last.ok, rec.spans[last.parent].name) == ("check", False, "chat.Last")


def test_an_absurd_number_from_a_service_is_ignored():
    with spans.recording("turn") as rec:
        call = spans.begin("chat.Find", "rpc")
        spans.attach(call, '[["Find",null,0,1' + "0" * 400 + ",true]]")
    assert len(rec.spans) == 2


def test_a_joined_step_is_as_long_as_its_work():
    """Not from the first call to the last: quick calls all through a slow turn
    looked like the slowest step of it (seen in Langfuse)."""
    with spans.recording("turn") as rec:
        for _ in range(3):
            with spans.step("open_db"):
                pass
            time.sleep(0.03)
    first = rec.spans[1]
    [_, one] = spans.joined(rec.spans)
    assert one.start == first.start and one.end - one.start < 0.02
    assert one.attrs["count"] == 3
