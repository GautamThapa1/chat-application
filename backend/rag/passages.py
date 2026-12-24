"""Blocks to passages, and Markdown text to blocks.

A table becomes a Markdown pipe table, repeated in parts when it is too long for
one passage, so each value stays with its column and row names. In a cell `\\`
is written `\\\\` and `|` is written `\\|`, so the text can be read back.
"""

from __future__ import annotations

import re

from backend.llm.chunking import split_text
from backend.rag import limits
from backend.rag.blocks import Block, Table, Text

_HEAD_LIMIT = 500  # a longer caption and names together lose the caption
_CUT = 200  # a name or first cell is cut to this when it is repeated
_CAPTION = 200
_MAX_COLUMNS = 100  # a wider Markdown "table" stays text: it comes from an untrusted file
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
_DELIMITER = re.compile(r" {0,3}\|?[ \t]*:?-+:?[ \t]*(\|[ \t]*:?-+:?[ \t]*)*\|?\s*$")


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _escape(cell: str) -> str:
    return cell.replace("\\", "\\\\").replace("|", "\\|")


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(_escape(cell) for cell in cells) + " |"


def _head(caption: str, names: list[str]) -> str:
    title = f"{caption}\n\n" if caption else ""
    return f"{title}{_line(names)}\n{_line(['---'] * len(names))}"


def _cut(text: str) -> str:
    if len(_escape(text)) <= _CUT:
        return text
    keep = _CUT - 1
    while len(_escape(text[:keep])) > _CUT - 1:
        keep -= 1
    return text[:keep] + "…"


def _pieces(cell: str, room: int) -> list[str]:
    """The cell in parts that each take at most `room` characters once escaped."""
    room = max(room, 1)
    size = room
    while True:
        pieces = split_text(cell, size)
        if size == 1 or all(len(_escape(piece)) <= room for piece in pieces):
            return pieces or [""]
        size = max(1, size * 3 // 4)


class _TableWriter:
    """The passages of one table. A column's name is written in full the first
    time and cut after that."""

    def __init__(self, table: Table, limit: int):
        self.limit = limit
        self.width = max([len(table.header), *(len(row) for row in table.rows)])
        self.names = self._padded(table.header)
        self.rows = table.rows
        self.caption = _one_line(table.caption)
        if len(_head(self.caption, self.names)) > _HEAD_LIMIT:
            self.caption = ""
        self.written: set[int] = set()
        self.found: list[str] = []

    def _padded(self, cells: list[str]) -> list[str]:
        return [_one_line(cell) for cell in cells] + [""] * (self.width - len(cells))

    def _head(self, columns) -> str:
        return _head(self.caption, [_cut(self.names[c]) if c in self.written else self.names[c]
                                    for c in columns])

    def _render(self, columns, values: list[str]) -> str:
        return f"{self._head(columns)}\n{_line(values)}"

    def _emit(self, columns, values: list[str]) -> None:
        self.found.append(self._render(columns, values))
        self.written.update(columns)

    def _split_cell(self, columns, before: list[str], cell: str) -> None:
        """One passage for each part of a cell; it is the last of `columns`."""
        room = self.limit - len(self._render(columns, [*before, ""]))
        for piece in _pieces(cell, room):
            self._emit(columns, [*before, piece])

    def _long_names(self) -> None:
        """A name too long to sit above values is written once, on its own."""
        for column, name in enumerate(self.names):
            if len(_escape(name)) > self.limit // 3:
                for piece in _pieces(name, self.limit - len(_head("", [""]) + "\n" + _line([""]))):
                    self.found.append(f"{_head('', [''])}\n{_line([piece])}")
                self.written.add(column)

    def _wide_row(self, row: list[str]) -> None:
        """A row too long for one passage: its columns in groups, each group
        beside the first cell."""
        key = row[0]
        if self.width == 1 or len(_escape(key)) > _CUT:
            if len(self._render([0], [key])) <= self.limit:
                self._emit([0], [key])
            else:
                self._split_cell([0], [], key)
            key = _cut(key)
        group: list[int] = []

        def values(columns):
            return [key, *(row[c] for c in columns)]

        def fits(columns):
            return len(self._render([0, *columns], values(columns))) <= self.limit

        for column in range(1, self.width):
            if group and not fits([*group, column]):
                self._emit([0, *group], values(group))
                group = []
            if not group and not fits([column]):
                self._split_cell([0, column], [key], row[column])
            else:
                group.append(column)
        if group:
            self._emit([0, *group], values(group))

    def passages(self, most: int | None) -> list[str]:
        if not self.width:
            return []
        rows = self.rows
        if not rows:  # names alone
            head = _head(self.caption, self.names)
            if len(head) <= self.limit:
                return [head]
            rows = [[""] * self.width]
        self._long_names()
        columns = range(self.width)
        current = ""  # the passage that whole rows are being added to
        for row in map(self._padded, rows):
            if most is not None and len(self.found) > most:
                break
            line = _line(row)
            if current and len(current) + 1 + len(line) <= self.limit:
                current += "\n" + line
                continue
            if current:
                self.found.append(current)
            current = f"{self._head(columns)}\n{line}"
            if len(current) <= self.limit:
                self.written.update(columns)
            else:
                current = ""
                self._wide_row(row)
        if current:
            self.found.append(current)
        return self.found


def table_passages(table: Table, limit: int, most: int | None = None) -> list[str]:
    """Passages of at most `limit` characters that hold every cell of the table.
    With `most`, it may stop as soon as there are more passages than that."""
    return _TableWriter(table, limit).passages(most)


def split(pages: list[tuple[int, list[Block]]]) -> list[tuple[int, str]]:
    """[(page, passage)]. A table is never put in a passage with text. It stops
    once there are more than a document may have; the caller refuses it then."""
    most = limits.max_chunks()
    found: list[tuple[int, str]] = []
    for page, blocks in pages:
        texts: list[str] = []

        def add_texts():
            found.extend((page, chunk) for chunk in split_text(
                "\n\n".join(texts), limits.CHUNK_CHARS, limits.CHUNK_OVERLAP))
            texts.clear()

        for block in blocks:
            if isinstance(block, Text):
                texts.append(block.text)
            else:
                add_texts()
                found.extend((page, passage) for passage in table_passages(
                    block, limits.CHUNK_CHARS, most - len(found)))
            if len(found) > most:
                return found[:most + 1]
        add_texts()
    return found


def _cells(line: str) -> list[str]:
    """The cells of one pipe table line."""
    line = line.strip()
    cells, ended_by_pipe, at = [""], False, 0
    while at < len(line):
        char = line[at]
        ended_by_pipe = char == "|"
        if char == "\\" and line[at + 1:at + 2] in ("\\", "|"):
            at += 1
            cells[-1] += line[at]
        elif char == "|":
            cells.append("")
        else:
            cells[-1] += char
        at += 1
    if line.startswith("|"):
        cells = cells[1:]
    if ended_by_pipe:
        cells = cells[:-1]
    return [cell.strip() for cell in cells]


def _column_names(lines: list[str], at: int) -> list[str] | None:
    """The names of the table that starts at `lines[at]`, or None if none does."""
    if at + 1 >= len(lines) or lines[at].startswith(("    ", "\t")):
        return None
    under = lines[at + 1]
    if "|" not in lines[at] or "|" not in under or not _DELIMITER.match(under):
        return None
    names = _cells(lines[at])
    return names if len(names) == len(_cells(under)) <= _MAX_COLUMNS else None


def markdown_blocks(text: str) -> list[Block]:
    """The pipe tables of a Markdown file, and the text between them."""
    lines = text.splitlines(keepends=True)
    blocks: list[Block] = []
    fence = ""  # the marks that opened the code block we are in
    start = at = 0  # `start` is where the text not yet taken begins
    while at < len(lines):
        mark = _FENCE.match(lines[at])
        if mark and not fence:
            fence = mark[1]
        elif mark and mark[1].startswith(fence) and lines[at].strip() == mark[1]:
            fence = ""
        names = None if fence else _column_names(lines, at)
        if names is None:
            at += 1
            continue
        before = "".join(lines[start:at]).strip()
        caption = ""
        if before:
            blocks.append(Text(before))
            last = before.splitlines()[-1].strip()
            caption = last if len(last) <= _CAPTION else ""
        width, rows = len(names), []
        at += 2
        while at < len(lines) and "|" in lines[at] and not _FENCE.match(lines[at]):
            cells = _cells(lines[at])
            if len(cells) > width:
                cells[width - 1:] = [" | ".join(cells[width - 1:])]
            rows.append(cells + [""] * (width - len(cells)))
            at += 1
        blocks.append(Table(names if any(names) else [], rows, caption))
        start = at
    rest = "".join(lines[start:]).strip()
    if rest:
        blocks.append(Text(rest))
    return blocks
