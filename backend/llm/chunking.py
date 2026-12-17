"""Split text into chunks for embedding.

Breaks at paragraphs first, then sentences, then words, and only inside a word
when one is longer than the limit. News stores one chunk per article; user
documents can later store several (``news_vectors.chunk_no``).
"""

from __future__ import annotations

import re

_LEVELS = (
    (re.compile(r"\n\s*\n"), "\n\n"),
    (re.compile(r"(?<=[.!?])\s+"), " "),
    (re.compile(r"\s+"), " "),
)


def _pack(text: str, limit: int, level: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    if level >= len(_LEVELS):
        return [text[i:i + limit] for i in range(0, len(text), limit)]
    pattern, joiner = _LEVELS[level]
    chunks: list[str] = []
    current = ""
    for part in (p.strip() for p in pattern.split(text)):
        if not part:
            continue
        if current and len(current) + len(joiner) + len(part) <= limit:
            current += joiner + part
            continue
        if current:
            chunks.append(current)
        current = ""
        if len(part) <= limit:
            current = part
        else:
            *whole, current = _pack(part, limit, level + 1)
            chunks.extend(whole)
    if current:
        chunks.append(current)
    return chunks


def _tail(chunk: str, overlap: int) -> str:
    """The last `overlap` characters of `chunk`, starting at a word."""
    if overlap <= 0:
        return ""
    if len(chunk) <= overlap:
        return chunk
    tail = chunk[-overlap:]
    if not chunk[-overlap - 1].isspace():
        _, _, tail = tail.partition(" ")
    return tail.strip()


def split_text(text: str, max_chars: int, overlap: int = 0) -> list[str]:
    """Chunks of at most `max_chars`, none empty; [] for blank text. Each chunk
    after the first starts with the tail of the one before, up to `overlap` characters."""
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("overlap must be smaller than max_chars.")
    text = (text or "").strip()
    if not text:
        return []
    chunks = _pack(text, max_chars - overlap if len(text) > max_chars else max_chars, 0)
    if overlap and len(chunks) > 1:
        chunks = chunks[:1] + [
            f"{_tail(before, overlap)} {after}".strip()
            for before, after in zip(chunks, chunks[1:])]
    return chunks
