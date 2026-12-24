"""What a page is made of: runs of text and tables."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Table:
    header: list[str]  # the column names; [] when the table has none
    rows: list[list[str]]
    caption: str = ""


Block = Text | Table
