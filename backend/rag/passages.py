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
# Markdown comes from an untrusted file: a table past these stays text.
_MAX_COLUMNS = 100
_MAX_CELLS = 150_000  # in one file; more than 300 passages could hold as tables
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
_MARK = re.compile(r":?-+:?")  # one cell of the line under the column names
_TOKEN = re.compile(r"\\[\\|]|\||[^\\|]+|\\")  # an escape, a pipe, or what is between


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
    cells: list[str] = []
    cell: list[str] = []
    token = ""
    for match in _TOKEN.finditer(line):
        token = match[0]
        if token == "|":
            cells.append("".join(cell))
            cell = []
        else:
            cell.append(token[1:] if token in ("\\\\", "\\|") else token)
    cells.append("".join(cell))
    if line.startswith("|"):
        cells = cells[1:]
    if token == "|":  # it ended with a pipe that closes the last cell
        cells = cells[:-1]
    return [cell.strip() for cell in cells]


def _opens(line: str) -> str:
    """The marks, if this line opens a code block; else ""."""
    mark = _FENCE.match(line)
    # ```x``` is inline code: no backtick may follow backtick marks.
    if not mark or (mark[1][0] == "`" and "`" in line[mark.end():]):
        return ""
    return mark[1]


def _column_names(lines: list[str], at: int) -> list[str] | None:
    """The names of the table that starts at `lines[at]`, or None if none does."""
    if at + 1 >= len(lines) or lines[at].startswith(("    ", "\t")):
        return None
    under = lines[at + 1]
    if ("|" not in lines[at] or "|" not in under or "-" not in under
            or under.startswith(("    ", "\t"))):
        return None
    marks = _cells(under)
    if not 0 < len(marks) <= _MAX_COLUMNS or not all(map(_MARK.fullmatch, marks)):
        return None
    names = _cells(lines[at])
    return names if len(names) == len(marks) else None


def markdown_blocks(text: str) -> list[Block]:
    """The pipe tables of a Markdown file, and the text between them."""
    lines = text.splitlines(keepends=True)
    blocks: list[Block] = []
    fence = ""  # the marks that opened the code block we are in
    start = at = 0  # `start` is where the text not yet taken begins
    room = _MAX_CELLS
    while at < len(lines):
        mark = _FENCE.match(lines[at])
        if not fence:
            fence = _opens(lines[at])
        elif mark and mark[1].startswith(fence) and lines[at].strip() == mark[1]:
            fence = ""
        names = None if fence else _column_names(lines, at)
        if names is None:
            at += 1
            continue
        width, end = len(names), at + 2
        while end < len(lines) and "|" in lines[end] and not _opens(lines[end]):
            end += 1
        cell_count = width * (end - at - 1)  # the names and the rows
        if cell_count > room:
            at = end  # left in the text that is not yet taken
            continue
        room -= cell_count
        before = "".join(lines[start:at]).strip()
        caption = ""
        if before:
            blocks.append(Text(before))
            last = before.splitlines()[-1].strip()
            if len(last) <= _CAPTION and not _opens(last):
                caption = last
        rows = []
        for line in lines[at + 2:end]:
            cells = _cells(line)
            if len(cells) > width:
                cells[width - 1:] = [" | ".join(cells[width - 1:])]
            rows.append(cells + [""] * (width - len(cells)))
        at = end
        blocks.append(Table(names if any(names) else [], rows, caption))
        start = at
    rest = "".join(lines[start:]).strip()
    if rest:
        blocks.append(Text(rest))
    return blocks
