"""What a page is made of: runs of text, tables and pictures, and their JSON form."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Table:
    header: list[str]  # the column names; [] when the table has none
    rows: list[list[str]]
    caption: str = ""
    # (left, right) of each column on its page, for layout.join_pages only: not kept in JSON.
    edges: tuple = field(default=(), compare=False, repr=False)


@dataclass(frozen=True)
class Picture:
    """The page is mostly a picture (a scan, a photo): what it shows is not read."""


Block = Text | Table | Picture
Pages = list[tuple[int, list[Block]]]


def flat(blocks: list[Block]) -> list[Block]:
    """The same text with no tables: a line for each row, its cells one space apart."""
    return [Text("\n".join(" ".join(filter(None, row)) for row in [block.header, *block.rows]
                            if any(row)))
            if isinstance(block, Table) else block for block in blocks]


def to_json(pages: Pages) -> str:
    """[[page, [block]]]: a text is its string, a table an object, a picture null."""
    return json.dumps([[number, [
        None if isinstance(block, Picture) else block.text if isinstance(block, Text)
        else {"header": block.header, "rows": block.rows, "caption": block.caption}
        for block in blocks]] for number, blocks in pages],
        ensure_ascii=False, separators=(",", ":"))


def _strings(value) -> list[str]:
    if type(value) is not list or not all(type(item) is str for item in value):
        raise ValueError("not a list of strings")
    return value


def _block(value) -> Block:
    if type(value) is str:
        return Text(value)
    if value is None:
        return Picture()
    if (type(value) is not dict or value.keys() != {"header", "rows", "caption"}
            or type(value["rows"]) is not list or type(value["caption"]) is not str):
        raise ValueError("not a block")
    return Table(_strings(value["header"]), [_strings(row) for row in value["rows"]],
                 value["caption"])


def size(table: Table) -> int:
    """Its cells, names included, once every row is as wide as the widest."""
    width = max([1, len(table.header), *map(len, table.rows)])
    return width * (len(table.rows) + 1)


def from_value(value, max_blocks: float = math.inf, max_cells: float = math.inf) -> Pages:
    """The pages in parsed JSON. It may come from a process that a hostile file
    took over: a ValueError unless it is what `to_json` writes, pages from 1 up,
    with no more blocks and cells than given."""
    if type(value) is not list:
        raise ValueError("not a list of pages")
    pages: Pages = []
    for number, page in enumerate(value, 1):
        if (type(page) is not list or len(page) != 2 or type(page[0]) is not int
                or page[0] != number or type(page[1]) is not list):
            raise ValueError("not a page")
        max_blocks -= len(page[1])
        if max_blocks < 0:
            raise ValueError("too many blocks")
        found = [_block(block) for block in page[1]]
        for block in found:
            if isinstance(block, Table):
                max_cells -= size(block)
        if max_cells < 0:
            raise ValueError("too many cells")
        pages.append((number, found))
    return pages


def from_json(text: str) -> Pages:
    return from_value(json.loads(text))
