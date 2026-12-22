"""Numbered sources and the citations code writes into a reply.

The model never sees or writes a link: a search tool gives each result a
number, the model cites `[n]`, and `render_citations` turns each known `[n]`
into a numbered Markdown link whose title is the source's label,
`[1](url "label")` (the browser draws these as badges and lists them in a
Sources pill; a source with no link becomes its bare label), numbered in the
order cited. It drops unknown numbers, and strips every other link. A passage of an uploaded
document has the address `#doc-<document>-<passage>`, which the browser opens itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

_MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\((?:[^()\s]|\([^)\s]*\)|\s+\"(?:\\.|[^\"\\])*\")*\)")
_BARE_LINK = re.compile(
    r"(?:\b[a-z][a-z0-9+.-]*://|\bwww\.|\b(?:javascript|data|vbscript|mailto):)\S+",
    re.IGNORECASE)
_CITATION = re.compile(r"\[(\d+)\]")
# A passage of the user's own document: the browser opens it (no web address).
_PASSAGE = re.compile(r"#doc-\d+-\d+", re.ASCII)
_SPACE_BEFORE_PUNCTUATION = re.compile(r"[ \t]+([.,;:!?)])")
_RUNS_OF_SPACES = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class Source:
    n: int
    label: str
    url: str | None


def _web_link(url: str | None) -> str | None:
    if url and _PASSAGE.fullmatch(url):
        return url
    parts = urlsplit(url or "")
    if parts.scheme in ("http", "https") and parts.netloc:
        return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
    return None


def number_sources(items: list[dict], start: int = 1) -> list[Source]:
    """One source per result, numbered from `start`; the label is its title."""
    return [Source(start + index, " ".join(str(item.get("label") or item.get("title")
                                                or "Source").split()),
                   item.get("url"))
            for index, item in enumerate(items)]


def render_citations(reply: str, sources: list[Source]) -> str:
    """`reply` with its `[n]` replaced by links to `sources`, and no other link."""
    known = {source.n: source for source in sources}
    shown: dict[int, int] = {}  # search number -> number in this reply

    def cite(match: re.Match) -> str:
        source = known.get(int(match.group(1)))
        if source is None:
            return ""
        url = _web_link(source.url)
        if not url:
            return source.label
        title = source.label.replace("\\", "\\\\").replace('"', '\\"')
        return f'[{shown.setdefault(source.n, len(shown) + 1)}]({url} "{title}")'

    # A link the model wrote keeps only its words ("[1](url)" stays the citation [1]).
    text = _MARKDOWN_LINK.sub(
        lambda m: f"[{m.group(1)}]" if m.group(1).isdigit() else m.group(1), reply)
    text = _BARE_LINK.sub("", text)
    # Tidy the model's words first: the links written next must stay as they are.
    text = _CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in known else "", text)
    text = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    text = _RUNS_OF_SPACES.sub(" ", text).strip()
    return _CITATION.sub(cite, text)
