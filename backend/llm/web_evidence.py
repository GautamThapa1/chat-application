"""What a web answer is written from: pages with a number each.

The text is untrusted. It is sent to the writing call and compared by
`web_check`; it never enters graph state, history or logs."""

from __future__ import annotations

import json
from dataclasses import dataclass

from google.genai import types

from backend.llm.web_search import MAX_TITLE_CHARS, Result

MAX_SOURCES = 8


@dataclass(frozen=True)
class Source:
    n: int
    title: str
    url: str
    published: str
    text: str


def build(results: list[Result], pages: dict[str, str], start: int = 1) -> list[Source]:
    """The results as sources numbered from `start`: the page if it was read
    (with the snippet, which may hold what the reading missed), else the snippet."""
    sources = []
    for number, result in enumerate(results, start):
        page = pages.get(result.url, "")
        text = page if result.content in page else f"{page}\n{result.content}".strip()
        sources.append(Source(
            number, result.title[:MAX_TITLE_CHARS], result.url, result.published, text))
    return sources


def as_content(payload: dict) -> types.Content:
    return types.Content(role="user", parts=[
        types.Part.from_text(text=json.dumps(payload, ensure_ascii=False))])


def for_model(sources: list[Source]) -> list[dict]:
    return [{"n": s.n, "title": s.title, "url": s.url, "published": s.published,
             "text": s.text} for s in sources]
