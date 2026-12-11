"""LangGraph behaviour the confirm step relies on (pinned before building on it)."""

import asyncio
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class S(TypedDict, total=False):
    log: list
    answer: str


def _graph(calls):
    def work(state):
        calls.append("work")
        return {"log": [*state.get("log", []), "work"]}

    def confirm(state):
        calls.append("confirm")
        answer = interrupt({"ask": "save?"})
        return {"answer": answer}

    builder = StateGraph(S)
    builder.add_node("work", work)
    builder.add_node("confirm", confirm)
    builder.add_edge(START, "work")
    builder.add_edge("work", "confirm")
    builder.add_edge("confirm", END)
    return builder.compile(checkpointer=InMemorySaver())


def test_resume_reruns_only_the_interrupted_node():
    calls = []
    graph = _graph(calls)
    config = {"configurable": {"thread_id": "t"}}

    async def scenario():
        await graph.ainvoke({"log": []}, config)
        assert graph.get_state(config).next == ("confirm",)
        result = await graph.ainvoke(Command(resume="yes"), config)
        return result

    assert asyncio.run(scenario())["answer"] == "yes"
    assert calls == ["work", "confirm", "confirm"]  # work did not run again


def test_new_input_on_an_interrupted_thread_starts_fresh():
    calls = []
    graph = _graph(calls)
    config = {"configurable": {"thread_id": "t"}}

    async def scenario():
        await graph.ainvoke({"log": []}, config)
        await graph.ainvoke({"log": []}, config)  # a new message, not a resume

    asyncio.run(scenario())
    assert calls == ["work", "confirm", "work", "confirm"]
