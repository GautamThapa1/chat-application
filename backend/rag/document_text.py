"""The text of an uploaded file. What it is comes from its bytes: a PDF by its
header, else UTF-8 text whose name ends in .txt or .md. The file is untrusted,
so every parser failure becomes one readable refusal."""

from __future__ import annotations

import io
import time

import pypdf

from backend.rag import limits, passages, store
from backend.rag.blocks import Block, Table, Text

WRONG_TYPE = "Only PDF, text and Markdown files are allowed."
UNREADABLE = "This PDF could not be read."
TOO_LONG = "This document is too long."
# A hostile PDF may take very long to read; checked between pages.
MAX_READ_SECONDS = 60


def _clean(text: str) -> str:
    """Without the characters SQLite and gRPC cannot hold."""
    return text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")


def _cleaned(block: Block) -> Block:
    if isinstance(block, Text):
        return Text(_clean(block.text))
    return Table([_clean(name) for name in block.header],
                 [[_clean(cell) for cell in row] for row in block.rows], _clean(block.caption))


def _pdf_pages(data: bytes) -> list[tuple[int, list[Block]]]:
    try:
        reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
        encrypted = bool(reader.is_encrypted)
        count = 0 if encrypted else len(reader.pages)
    except Exception:
        raise store.InvalidInput(UNREADABLE) from None
    if encrypted:
        raise store.InvalidInput("This PDF is password protected.")
    if count < 1:
        raise store.InvalidInput(UNREADABLE)
    if count > limits.max_pages():
        raise store.InvalidInput(f"This PDF has more than {limits.max_pages()} pages.")
    deadline = time.monotonic() + MAX_READ_SECONDS
    room = limits.max_chunks() * limits.CHUNK_CHARS
    pages = []
    for number in range(1, count + 1):
        if time.monotonic() > deadline:
            raise store.InvalidInput(UNREADABLE)
        try:
            text = reader.pages[number - 1].extract_text() or ""
        except Exception:
            raise store.InvalidInput(UNREADABLE) from None
        room -= len(text)
        if room < 0:
            raise store.InvalidInput(TOO_LONG)
        pages.append((number, [Text(text)]))
    return pages


def extract(filename: str, data: bytes) -> tuple[str, int, list[tuple[int, list[Block]]]]:
    """(kind, page count, [(page, blocks)]); a text file is one page numbered 0."""
    if data.startswith(b"%PDF-"):
        pages = _pdf_pages(data)
        return "pdf", len(pages), [(number, [_cleaned(block) for block in blocks])
                                   for number, blocks in pages]
    name = filename.lower()
    kind = "txt" if name.endswith(".txt") else "md" if name.endswith(".md") else ""
    if not kind or b"\x00" in data:
        raise store.InvalidInput(WRONG_TYPE)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise store.InvalidInput(WRONG_TYPE) from None
    if kind == "txt":
        blocks = [Text(text)]
    elif len(text) > limits.max_chunks() * limits.CHUNK_CHARS:
        raise store.InvalidInput(TOO_LONG)  # before its tables take memory
    else:
        blocks = passages.markdown_blocks(text)
    return kind, 0, [(0, [_cleaned(block) for block in blocks])]
