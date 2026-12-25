"""The text of an uploaded file. What it is comes from its bytes: a PDF by its
header, else UTF-8 text whose name ends in .txt or .md. The file is untrusted,
so every parser failure becomes one readable refusal, and a PDF is parsed in
another process with limited memory and time. That one is given no secrets in its
environment, but it runs as the same user, so it is not a full sandbox."""

from __future__ import annotations

import json
import logging
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path

from backend.rag import limits, passages, read_pdf, store
from backend.rag.blocks import Block, Pages, Picture, Table, Text, from_value

logger = logging.getLogger(__name__)

WRONG_TYPE = "Only PDF, text and Markdown files are allowed."
UNREADABLE = "This PDF could not be read."
TOO_LONG = "This document is too long."
READ_COMMAND = [sys.executable, "-m", "backend.rag.read_pdf"]
READ_SECONDS = limits.READ_SECONDS
_REFUSALS = {"encrypted": "This PDF is password protected.",
             "pages": "This PDF has more than {max_pages} pages.",
             "long": TOO_LONG}
_ROOT = Path(__file__).resolve().parents[2]
_READER_ENV = ("PATH", "LANG", "LD_LIBRARY_PATH")
_PIPE_BYTES = 64 * 1024


class ReaderFailed(Exception):
    """(why, exit code): the process that reads a PDF gave no answer."""

    def __init__(self, why: str, code: int | None = None):
        super().__init__(why, code)


def _clean(text: str) -> str:
    """Without the characters SQLite and gRPC cannot hold."""
    return text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")


def picture_pages(pages: Pages) -> int:
    """How many pages are mostly a picture that was not read."""
    return sum(any(isinstance(block, Picture) for block in blocks) for _, blocks in pages)


def _cleaned(block: Block) -> Block:
    if isinstance(block, Picture):
        return block
    if isinstance(block, Text):
        return Text(_clean(block.text))
    return Table([_clean(name) for name in block.header],
                 [[_clean(cell) for cell in row] for row in block.rows], _clean(block.caption))


def _run_reader(command: list[str], data: bytes, most: int, deadline: float) -> bytes:
    """What the command writes when given `data`. It is killed at the deadline or
    past `most` bytes. It and what it started have ended when this returns or raises."""
    env = {name: os.environ[name] for name in _READER_ENV if name in os.environ}
    left, output = memoryview(data), bytearray()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, bufsize=0, cwd=_ROOT, env=env,
                          start_new_session=True) as child:
        try:
            with selectors.DefaultSelector() as pipes:
                os.set_blocking(child.stdin.fileno(), False)
                pipes.register(child.stdin, selectors.EVENT_WRITE)
                pipes.register(child.stdout, selectors.EVENT_READ)
                while child.stdout in pipes.get_map():
                    if time.monotonic() >= deadline:
                        raise ReaderFailed("time")
                    for key, _ in pipes.select(deadline - time.monotonic()):
                        if key.fileobj is child.stdout:
                            part = child.stdout.read(_PIPE_BYTES)
                            output += part
                            if len(output) > most:
                                raise ReaderFailed("size")
                            if not part:
                                pipes.unregister(child.stdout)
                            continue
                        try:
                            left = left[child.stdin.write(left[:_PIPE_BYTES]) or 0:]
                        except BrokenPipeError:  # it stopped reading; its exit code says why
                            left = left[:0]
                        if not left:
                            pipes.unregister(child.stdin)
                            child.stdin.close()
            # Not child.wait: until it is collected, its number names only its own group.
            while not os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG):
                if time.monotonic() >= deadline:
                    raise ReaderFailed("time")
                time.sleep(0.005)
        finally:
            os.killpg(child.pid, signal.SIGKILL)
        code = child.wait()
    if code:
        raise ReaderFailed("exit", code)
    return bytes(output)


def _answer(data: bytes, max_pages: int, max_chars: int, started: float) -> bytes:
    """What the reader writes. pdfium ends its process on some files, when memory
    runs out for one, so after a crash the file is read once more without it."""
    # 4: the most bytes a character takes, but for control characters.
    most, deadline = 4 * max_chars + limits.SPARE_BYTES, started + READ_SECONDS
    command = [*READ_COMMAND, str(max_pages), str(max_chars)]
    if limits.layout_enabled():
        try:
            return _run_reader([*command, "1"], data, most, deadline)
        except ReaderFailed as exc:
            why, code = exc.args
            if why != "exit" or code > 0:
                raise
            logger.warning("Reading the layout of a PDF crashed exit=%d ms=%d", code,
                           (time.monotonic() - started) * 1000)
    return _run_reader([*command, "0"], data, most, deadline)


def _pdf_pages(data: bytes) -> Pages:
    """Read by a process of its own (read_pdf.py), whose answer is not trusted."""
    started = time.monotonic()
    max_pages, max_chars = limits.max_pages(), limits.max_chunks() * limits.CHUNK_CHARS
    try:
        output = _answer(data, max_pages, max_chars, started)
        max_cells = max_chars // limits.CELL_CHARS
        # Small parts take far more memory once parsed. This counts them, and the
        # same characters in the text: at most one for each character, and three a cell.
        if sum(map(output.count, (b",", b"[", b"{"))) > max_chars + 3 * max_cells:
            raise ValueError("too many parts")
        found = json.loads(output)
        del output
        if type(found) is not dict:
            raise ValueError("not an answer")
        refused, cause = found.get("refused"), found.get("cause", "")
        if refused is None:
            pages = from_value(found.get("pages"), limits.BLOCKS_PER_PAGE * max_pages, max_cells)
            plain = found.get("plain")
            if (type(plain) is not int or not 1 <= len(pages) <= max_pages
                    or cause not in ("", *read_pdf.CAUSES)):
                raise ValueError("not an answer")
        elif refused == "unreadable":
            if cause not in read_pdf.CAUSES:
                raise ValueError("not a cause")
        elif refused not in _REFUSALS:
            raise ValueError("not a reason")
    except Exception as exc:
        reason, code = exc.args if isinstance(exc, ReaderFailed) else (type(exc).__name__, 0)
        logger.warning("Reading a PDF failed reason=%s exit=%s ms=%d", reason, code,
                       (time.monotonic() - started) * 1000)
        raise store.InvalidInput(UNREADABLE) from None
    if refused == "unreadable":
        logger.warning("A PDF was unreadable cause=%s ms=%d", cause,
                       (time.monotonic() - started) * 1000)
        raise store.InvalidInput(UNREADABLE)
    if refused is not None:
        raise store.InvalidInput(_REFUSALS[refused].format(max_pages=max_pages))
    if cause:  # "import": the parser itself is missing or broken, for every file
        logger.warning("The layout of a PDF was not read cause=%s", cause)
    logger.info("Read a PDF pages=%d tables=%d pictures=%d plain=%d ms=%d", len(pages),
                sum(isinstance(block, Table) for _, blocks in pages for block in blocks),
                picture_pages(pages),
                plain, (time.monotonic() - started) * 1000)
    return pages


def extract(filename: str, data: bytes, *,
            tables: bool = True) -> tuple[str, int, Pages]:
    """(kind, page count, [(page, blocks)]); a text file is one page numbered 0.
    Without `tables`, those of a Markdown file stay in its text."""
    if data.startswith(b"%PDF-"):
        pages = _pdf_pages(data)
        return "pdf", len(pages), [(number, [_cleaned(block) for block in blocks])
                                   for number, blocks in pages]
    name = filename.lower()
    kind = "txt" if name.endswith(".txt") else "md" if name.endswith(".md") else ""
    if not kind or b"\x00" in data:
        raise store.InvalidInput(WRONG_TYPE)
    try:
        text = _clean(data.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise store.InvalidInput(WRONG_TYPE) from None
    blocks = passages.markdown_blocks(text) if kind == "md" and tables else [Text(text)]
    return kind, 0, [(0, blocks)]
