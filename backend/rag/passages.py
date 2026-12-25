"""Blocks to passages, and Markdown text to blocks.

A table becomes a Markdown pipe table, repeated in parts when it is too long for
one passage, so each value stays with its column and row names. In a cell `\\`
is written `\\\\` and `|` is written `\\|`, so the text can be read back.
"""

from __future__ import annotations

import re

from backend.llm.chunking import split_text
from backend.rag import limits
from backend.rag.blocks import Block, Picture, Table, Text

_HEAD_LIMIT = 500  # a longer caption and names together lose the caption
_CUT = 200  # a name or first cell is cut to this when it is repeated
_CAPTION = 200
# Markdown comes from an untrusted file: a table past these stays text.
_MAX_COLUMNS = 100
_MAX_CELLS = 150_000  # in one file; more than 300 passages could hold as tables
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
# Where str.splitlines ends a line.
_BREAK = re.compile("\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")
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
            if isinstance(block, Picture):
                continue
            if isinstance(block, Text):
                texts.append(block.text)
            else:
                table = table_passages(block, limits.CHUNK_CHARS, most - len(found))
                caption = _one_line(block.caption)
                if (caption and _one_line(" ".join(texts)) == caption
                        and table and table[0].startswith(f"{caption}\n\n")):
                    texts.clear()  # the table's passages say it already
                add_texts()
                found.extend((page, passage) for passage in table)
            if len(found) > most:
                return found[:most + 1]
        add_texts()
    return found


def _cells(line: str, most: int) -> list[str]:
    """The cells of one pipe table line, at most `most`: the last one takes the
    rest of a line that has more, pipes included."""
    line = line.strip()
    start = 1 if line.startswith("|") else 0
    cells: list[str] = []
    cell: list[str] = []
    token = line[:start]
    for match in _TOKEN.finditer(line, start):
        token = match[0]
        if token == "|" and len(cells) < most - 1:
            cells.append("".join(cell).strip())
            cell = []
        else:
            cell.append(token[1:] if token in ("\\\\", "\\|") else token)
    if token == "|":  # it ended with a pipe that closes the last cell
        if not cell:
            return cells
        cell.pop()
    cells.append("".join(cell).strip())
    return cells


def _opens(line: str) -> str:
    """The marks, if this line opens a code block; else ""."""
    mark = _FENCE.match(line)
    # ```x``` is inline code: no backtick may follow backtick marks.
    if not mark or (mark[1][0] == "`" and "`" in line[mark.end():]):
        return ""
    return mark[1]


def _column_names(line: str, under: str) -> list[str] | None:
    """The names of the table that starts with these two lines, or None if none does."""
    if ("|" not in line or "|" not in under or "-" not in under
            or line.startswith(("    ", "\t")) or under.startswith(("    ", "\t"))):
        return None
    marks = _cells(under, _MAX_COLUMNS + 1)
    if not 0 < len(marks) <= _MAX_COLUMNS or not all(map(_MARK.fullmatch, marks)):
        return None
    names = _cells(line, _MAX_COLUMNS + 1)
    return names if len(names) == len(marks) else None


def _line_end(text: str, at: int) -> int:
    """Where the line that starts at `at` ends, its line break included."""
    found = _BREAK.search(text, at)
    return found.end() if found else len(text)


def _rows_end(text: str, at: int) -> tuple[int, int]:
    """(where the table rows that start at `at` end, how many there are)"""
    count = 0
    while at < len(text):
        end = _line_end(text, at)
        line = text[at:end]
        if "|" not in line or _opens(line):
            break
        at, count = end, count + 1
    return at, count


def markdown_blocks(text: str) -> list[Block]:
    """The pipe tables of a Markdown file, and the text between them. It goes
    line by line: a list of all lines takes many times the memory of the file."""
    blocks: list[Block] = []
    fence = ""  # the marks that opened the code block we are in
    start = at = 0  # `start` is where the text not yet taken begins
    last = ""  # its last line that is not blank
    room = _MAX_CELLS
    while at < len(text):
        end = _line_end(text, at)
        line = text[at:end]
        mark = _FENCE.match(line)
        if not fence:
            fence = _opens(line)
        elif mark and mark[1].startswith(fence) and line.strip() == mark[1]:
            fence = ""
        names = None
        if not fence and "|" in line:
            rows_start = _line_end(text, end)
            names = _column_names(line, text[end:rows_start])
        if names is None:
            at = end
            if not line.isspace():
                last = line
            continue
        width = len(names)
        rows_end, count = _rows_end(text, rows_start)
        if width * (count + 1) > room:  # the names and the rows
            at, last = rows_end, ""  # left in the text that is not yet taken
            continue
        room -= width * (count + 1)
        before = text[start:at].strip()
        if before:
            blocks.append(Text(before))
        caption = last.strip()
        if len(caption) > _CAPTION or _opens(caption):
            caption = ""
        rows = []
        at = rows_start
        while at < rows_end:
            end = _line_end(text, at)
            cells = _cells(text[at:end], width)
            rows.append(cells + [""] * (width - len(cells)))
            at = end
        blocks.append(Table(names if any(names) else [], rows, caption))
        start, last = at, ""
    rest = text[start:].strip()
    if rest:
        blocks.append(Text(rest))
    return blocks
