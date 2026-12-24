"""Reads one PDF in a process of its own: a hostile file can crash or stall only
this. It loads no database, network or settings code.

python -m backend.rag.read_pdf <max_pages> <max_chars> <layout 0|1> takes the PDF
on stdin and writes {"pages": <blocks.to_json>, "plain": <pages read as plain
text>}, {"refused": "encrypted"|"pages"|"long"} or {"refused": "unreadable",
"cause": <one of CAUSES>}."""

from __future__ import annotations

import io
import json
import resource
import sys
import time

from backend.rag import blocks, limits

# Address space. The host has 512 MB for every service. Ordinary PDFs, and 50
# dense pages of nearly 4 MB, need up to 83 MB.
MEMORY_BYTES = 256 * 1024 ** 2
KILL_ORDER = "/proc/self/oom_score_adj"  # 1000: the first to go when memory runs out
# A hostile PDF may take very long to read; checked between pages.
MAX_READ_SECONDS = 60


CAUSES = ("import", "memory", "time", "parser")  # why a file is unreadable; logged


class Refused(Exception):
    """The file cannot be used; the message is the reason's name."""


class Unreadable(Exception):
    """The message is one of CAUSES."""


def _limit_process() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    # The service stops a slow reader itself; this is for one whose service has died.
    resource.setrlimit(resource.RLIMIT_CPU, (limits.READ_SECONDS, limits.READ_SECONDS))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # a crash writes no copy of the file
    try:
        with open(KILL_ORDER, "w") as order:
            order.write("1000")
    except OSError:
        pass  # not Linux, or not allowed: the memory limit still holds


def read(data: bytes, max_pages: int, max_chars: int, layout: bool) -> tuple[blocks.Pages, int]:
    """(pages, how many of them are plain text). `layout` changes nothing yet."""
    import pypdf

    reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
    if reader.is_encrypted:
        raise Refused("encrypted")
    count = len(reader.pages)
    if count < 1:
        raise Unreadable("parser")
    if count > max_pages:
        raise Refused("pages")
    deadline = time.monotonic() + MAX_READ_SECONDS
    pages: blocks.Pages = []
    for number in range(1, count + 1):
        if time.monotonic() > deadline:
            raise Unreadable("time")
        text = reader.pages[number - 1].extract_text() or ""
        max_chars -= len(text)
        if max_chars < 0:
            raise Refused("long")
        pages.append((number, [blocks.Text(text)]))
    return pages, count


def _cause(exc: Exception) -> str:
    if isinstance(exc, Unreadable):
        return str(exc)
    if isinstance(exc, ImportError):
        return "import"
    return "memory" if isinstance(exc, MemoryError) else "parser"


def main() -> None:
    _limit_process()
    max_pages, max_chars, layout = map(int, sys.argv[1:])
    cause = ""
    try:
        pages, plain = read(sys.stdin.buffer.read(), max_pages, max_chars, bool(layout))
        answer = f'{{"pages": {blocks.to_json(pages)}, "plain": {plain}}}'
    except Refused as exc:
        answer = json.dumps({"refused": str(exc)})
    except Exception as exc:  # whatever the parser fails with
        cause = _cause(exc)
    if cause:  # out here, where all that the reading held is free again
        answer = json.dumps({"refused": "unreadable", "cause": cause})
    # A PDF may hold halves of characters, which plain UTF-8 cannot.
    sys.stdout.buffer.write(answer.encode("utf-8", "surrogatepass"))


if __name__ == "__main__":
    main()
