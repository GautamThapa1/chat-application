"""The words and lines of one PDF page to blocks: tables, page columns and text.

Pure geometry, no PDF library. A wrong table is worse than none, so whatever is
not clearly a table or page columns stays text, in the order the file draws it.
Coordinates are points from the top left of the page as it is read."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from statistics import median
from typing import NamedTuple

from backend.rag.blocks import Block, Pages, Table, Text

THIN = 2  # a box thinner than this is a line
SNAP = 3  # lines this close are one
MAX_RULES = 2_000  # a page with more is a drawing: its lines are not looked at
MAX_GRID = 10_000  # cells of one ruled table, empty ones included
GUTTER = 8  # the least width of the empty strip between two columns
GUTTER_HEIGHTS = 0.6  # and in word heights: a large heading has wide spaces
MIN_LINES = 3  # neighbouring lines that must share a gutter
SHORT_CELL = 3  # words
EDGES = 5  # how far the columns of a continued table may move
MAX_PAGE_COLUMNS = 3
MAX_CUTS = 8  # places tried to end a table that is none as a whole
CAPTION = 200  # characters
CLOSER = 0.8  # of the usual row distance: a line this close belongs to the row above
LEAP = 4  # line heights: lines further apart are not one table, nor its caption
WIDER = 5  # line heights: how far a name may be beside the outer columns
NEAR = 1.5  # row distances: names this close above the rows are theirs
FAR = 2.6  # row distances: names this close leave it open whether the first row is names
MOSTLY = 0.6  # the part of a column's cells that must be numbers, or line up
APART = 0.35  # word heights: two numbers further apart are not one
WIDE = 1.35  # usual spaces: words further apart may be in two columns
OVER = 2  # how far a word may stick out over a border
SAME_SPACE = 1.2  # usual spaces: text goes on over a border with no more than this
LEVEL = 0.25  # word heights: lines this close stand beside each other
FILLED = 0.5  # the part of a table's rows with more than one cell
WRAPPED = 1.4  # line heights: the lines of one cell are no further apart
EVEN = 1.1  # usual row distances: a last row of one cell is no further
# What stands apart from the rows, in usual gaps, or the gap and this many heights:
_NAMES_APART = (3, 1.5)
_TABLES_APART = (2, 0.8)
# Page columns:
_NARROWEST = 0.15  # of the page
_LINES_FILLED = 0.7  # of the width, by the median line of a column
_STARTS_ALIKE = 0.5  # the part of the lines that must line up
_ABOVE_COLUMNS = 1.5  # heights: a line on the right this far above is not in them
# Sentences that go on from line to line: lines that start with a small letter, or
# in a script without them the part of the width that is filled.
_SMALL_STARTS = 0.3
_FULL_LINES = 0.8
# Boxes around paragraphs are not a table, in words:
_BIG_CELL = 60  # one cell this long that holds most of the text
_LONG_CELLS = 25  # the median cell
_NAME = 15  # the longest name of a column

# 1,250.00  -5%  (300)  $5  Rs 450  NPR 20  10 GB  2026-03-12  10:30
_NUMBER = re.compile(r"[^\w]*(?:(?:[A-Z]{3}|Rs|रु|रू)\.?\s?)?[^\w]*\d[\d.,'’\s/:–—-]*"
                     r"(?:[^\W\d]{1,3}\.?)?[^\w]*")
_MARKER = re.compile(r"\(?\w{1,4}[.)]|\W")  # 1.  a)  (iv)  •
# "3", "- 3 -", "3 / 9" as a whole line, "Page 3 of 9" also beside other words. Not
# "01/2024", a month, nor "03".
_PAGE_NUMBER = re.compile(r"^\W*([1-9]\d{0,2})(?: ?(?:/|of) ?(\d+))?\W*$|\b(?:page|pg\.?|p\.) ?"
                          r"([1-9]\d{0,2})\b(?: ?(?:/|of) ?(\d+))?", re.IGNORECASE)
MOST_PAGES = 999
PAGES_OFF = 20  # a page's own number may be this far from its place in the file
_YEAR = re.compile(r"(?:19|20)\d\d|\d{1,2}(?:st|nd|rd|th)")  # 2024 or 1st: also a name
_DASH = re.compile("[-–—]+")
# Scripts written without spaces: Thai, Lao, Burmese, Khmer, Chinese and Japanese.
_UNSPACED = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u2e80-\u9fff\uf900-\ufaff"
                       "\U00020000-\U0003ffff]")


class Word(NamedTuple):
    text: str
    x0: float
    top: float
    x1: float
    bottom: float


class Rule(NamedTuple):
    """A drawn line or box."""
    x0: float
    top: float
    x1: float
    bottom: float


Span = tuple[float, float]


@dataclass(eq=False)
class _Line:
    words: list[Word]  # from left to right
    middle: float
    height: float

    @cached_property
    def spans(self) -> list[Span]:
        """Where it has words; a gap too small to be a gutter counts as words."""
        return _merged([(word.x0, word.x1) for word in self.words], _gutter(self.height))


@dataclass
class _Found:
    """A table and its place on the page."""
    table: Table
    x0: float
    top: float
    x1: float
    bottom: float
    step: float = 0  # from one row to the next, if no lines are around them

    @property
    def middle(self) -> float:
        return self.top

    @property
    def spans(self) -> list[Span]:
        return [(self.x0, self.x1)]


@dataclass
class _Row:
    lines: list[_Line]
    cells: list[list[Word]]


def _gutter(height: float) -> float:
    return max(GUTTER, GUTTER_HEIGHTS * height)


def _merged(spans: list[Span], gap: float) -> list[Span]:
    """The spans from left to right, those less than `gap` apart as one."""
    found: list[Span] = []
    for start, end in sorted(spans):
        if found and start - found[-1][1] < gap:
            found[-1] = (found[-1][0], max(end, found[-1][1]))
        else:
            found.append((start, end))
    return found


def _middle(word: Word) -> float:
    return (word.top + word.bottom) / 2


def _center(word: Word) -> float:
    return (word.x0 + word.x1) / 2


def _words_in(text: str) -> int:
    unspaced = len(_UNSPACED.findall(text))
    return max(len(text.split()), (unspaced + 2) // 3)


def is_number(text: str) -> bool:
    return len(text) < 40 and _NUMBER.fullmatch(text) is not None


def _lines(words: list[Word]) -> list[_Line]:
    lines: list[_Line] = []
    for word in sorted(words, key=_middle):
        height = word.bottom - word.top
        if lines and _middle(word) - lines[-1].middle < min(height, lines[-1].height) / 2:
            lines[-1].words.append(word)
        else:
            lines.append(_Line([word], _middle(word), height))
    for line in lines:
        line.words.sort(key=lambda word: word.x0)
        line.middle = median(map(_middle, line.words))
        line.height = median(word.bottom - word.top for word in line.words)
    return lines


def _spaces(lines: list[_Line]) -> list[float]:
    """Those between the words, in word heights."""
    return [(after.x0 - word.x1) / line.height for line in lines if line.height > 0
            for word, after in zip(line.words, line.words[1:])]


class _Page:
    def __init__(self, words: list[Word], rules: list[Rule], width: float):
        self.width = width
        self.order = {id(word): at for at, word in enumerate(words)}
        spaces = sorted(space for space in _spaces(_lines(words)) if 0.1 < space < 1)
        # In one font they are all as wide; between columns they are wider.
        self.space = spaces[len(spaces) // 10] if spaces else 1
        self.across, self.down = _segments(rules) if len(rules) <= MAX_RULES else ([], [])

    # ---------- Text ----------

    def _drawn(self, words: list[Word]) -> list[Word]:
        return sorted(words, key=lambda word: self.order[id(word)])

    def _cell(self, words: list[Word]) -> str:
        return " ".join(word.text for word in self._drawn(words))

    def _text(self, words: list[Word]) -> str:
        """In the order drawn, which is how a PDF was always read here."""
        parts: list[str] = []
        before = None
        for word in self._drawn(words):
            if before:
                apart = abs(_middle(word) - _middle(before))
                near = min(word.bottom - word.top, before.bottom - before.top) / 2
                parts.append(" " if apart < near else "\n")
            parts.append(word.text)
            before = word
        return "".join(parts)

    # ---------- Ruled tables ----------

    def ruled(self, words: list[Word]) -> tuple[list[_Found], list[Word]]:
        """The tables drawn with lines, and the words outside them."""
        tables: list[_Found] = []
        grids = [_grid(*part) for part in _connected(self.across, self.down)]
        # The smallest first: a table in a cell of a larger one is the real one.
        for grid in sorted(filter(None, grids), key=_Grid.area):
            box = (grid.xs[0], grid.ys[0], grid.xs[-1], grid.ys[-1])
            if any(box[0] < t.x1 and t.x0 < box[2] and box[1] < t.bottom and t.top < box[3]
                   for t in tables):
                continue
            inside, outside = [], []
            for word in words:
                in_box = (box[0] <= _center(word) <= box[2] and box[1] <= _middle(word) <= box[3])
                (inside if in_box else outside).append(word)
            found = self._ruled_table(grid, inside) if inside else None
            if found:
                table, above = found
                top = min((word.top for row in table[1] for cell in row for word in cell),
                          default=box[1])
                words = outside + above
                tables.append(_Found(self._table(*table), box[0], max(box[1], min(top, box[3])),
                                     box[2], box[3]))
        return tables, words

    def _ruled_table(self, grid: _Grid, words: list[Word]):
        """((columns, rows), the words of a title row on top), or None"""
        cells: dict[tuple[int, int], list[Word]] = {}
        for word in words:
            cells.setdefault(grid.cell(_center(word), _middle(word)), []).append(word)
        sizes = [_words_in(self._cell(cell)) for cell in cells.values()]
        if median(sizes) > _LONG_CELLS or max(sizes) > max(_BIG_CELL, sum(sizes) / 2):
            return None
        rows = [[cells.get((r, c), []) for c in range(len(grid.xs) - 1)]
                for r in range(len(grid.ys) - 1)]
        rows = [row for row in rows if any(row)]
        used = [c for c in range(len(grid.xs) - 1) if any(row[c] for row in rows)]
        rows = [[row[c] for c in used] for row in rows]
        columns = [(grid.xs[c], grid.xs[c + 1]) for c in used]
        above: list[Word] = []
        if len(rows) > 2 and rows[0][0] and not any(rows[0][1:]) and self._names(rows[1]):
            # A title if its cell is as wide as the table, else a row with empty cells.
            at = _middle(rows[0][0][0])
            if grid.cell(grid.xs[0], at) == grid.cell(grid.xs[-1], at):
                above = rows.pop(0)[0]
        if len(used) < 2 or len(rows) < 2:
            return None
        # Names above numbers may be on several lines; it is clear what they are.
        named = self._names(rows[0]) and self._over_numbers(rows)
        if (self._runs_over(grid, words) or self._holds_columns(rows)
                or any(map(self._holds_rows, rows[named:]))
                # With lines around the columns only, one drawn row holds them all.
                or len(rows) - named < MIN_LINES and any(
                    self._may_be_rows(row, columns) for row in rows[named:])):
            return None
        return (columns, rows), above

    def _runs_over(self, grid: _Grid, words: list[Word]) -> bool:
        """Whether text runs over a border into the next cell: what stands there may
        belong to either."""
        inside, across = [], []
        for line in _lines(words):
            for word in line.words:
                if (grid.cell(word.x0 + OVER, line.middle)
                        != grid.cell(max(word.x1 - OVER, word.x0 + OVER), line.middle)):
                    return True
            for word, after in zip(line.words, line.words[1:]):
                same = (grid.cell(_center(word), line.middle)
                        == grid.cell(_center(after), line.middle))
                (inside if same else across).append(after.x0 - word.x1)
        return bool(inside) and any(gap < SAME_SPACE * median(inside) for gap in across)

    def _holds_columns(self, rows: list[list[list[Word]]]) -> bool:
        """Whether a drawn column is more than one: a line in it has a gap that no
        other line closes."""
        for cells in zip(*rows):
            lines = [line for cell in cells for line in _lines(cell)]
            wide = [line for line in lines if len(line.spans) > 1]
            if not wide:
                continue
            spans: list[Span] = []
            for line in lines:
                spans = _merged(spans + line.spans, _gutter(line.height))
            for left, _ in _gaps(spans):
                signs = {self._cell([word for word in line.words if word.x0 < left])
                         for line in wide}
                # "Rs     500" has its currency at the left border.
                if len(signs) > 1 or any(map(str.isdigit, "".join(signs))) or len(wide) < 2:
                    return True
        return False

    def _holds_rows(self, row: list[list[Word]]) -> bool:
        """Whether a drawn row is more than one, with no line between them."""
        for cell in row:
            lines = _lines(cell)
            if len(lines) < 2:
                continue
            places = [self.order[id(word)] for word in cell]
            if max(places) - min(places) >= len(places):  # drawn in turn with other cells
                return True
            if sum(is_number(self._cell(line.words)) for line in lines) > 1:
                return True
        return False

    def _may_be_rows(self, row: list[list[Word]], columns: list[Span]) -> bool:
        """Whether a cell of several lines may be a cell of several rows: another cell
        is level with a later line, or with the first while the lines end before the
        cell is full."""
        lines = [_lines(cell) for cell in row]
        for c, (own, (left, right)) in enumerate(zip(lines, columns)):
            if len(own) < 2:
                continue
            others = [line for cell in lines[:c] + lines[c + 1:] for line in cell]
            edge = min(10, *(line.words[0].x0 - left for line in own))
            room = right - edge
            single = median(_words_in(self._cell(line.words)) for line in own) < 2
            early = single or any(
                line.words[-1].x1 + line.height / 4 + below.words[0].x1 - below.words[0].x0 < room
                for line, below in zip(own, own[1:]))
            if early and not others or any(
                    abs(other.middle - line.middle) < LEVEL * line.height
                    for line in own[not early:] for other in others):
                return True
        return False

    def _names(self, row: list[list[Word]]) -> bool:
        return _may_be_names([self._cell(cell) for cell in row])

    def _table(self, columns: list[Span], rows: list[list[list[Word]]]) -> Table:
        # Two columns of words are a form as often as a table with names.
        named = len(rows) > 1 and (self._corner(rows) or self._names(rows[0]) and (
            len(columns) > 2 or self._over_numbers(rows)))
        texts = [[self._cell(cell) for cell in row] for row in rows]
        return Table(texts[0] if named else [], texts[1:] if named else texts,
                     edges=tuple(columns))

    def _corner(self, rows: list[list[list[Word]]]) -> bool:
        """Names with an empty corner: | | Price | Seats | above names and numbers."""
        first, *rest = rows
        return (len(first) > 2 and not first[0] and self._names(first[1:])
                and all(row[0] for row in rest)
                and any(self._is_numeric([row[c] for row in rest]) for c in range(1, len(first))))

    def _is_numeric(self, cells: list[list[Word]]) -> bool:
        return _is_numeric(map(self._cell, cells))

    # ---------- Aligned tables ----------

    def _rows(self, lines: list[_Line], borders: list[float]) -> list[_Row]:
        """The rows of a table whose columns are parted at `borders`. A line much
        closer to the one above than rows usually are continues it."""
        split = [_Row([line], _split(line.words, borders)) for line in lines]
        # Lines that overlap are never two rows: cells are centred beside a longer one.
        starts = [distance for row, distance in zip(split[1:], _distances(split))
                  if row.cells[0] and any(row.cells[1:])
                  and distance > CLOSER * row.lines[0].height]
        usual = median(starts) if starts else 0
        # Two lines of words with numbers below are names; else they may be two rows.
        over_numbers = self._over_numbers([row.cells for row in split])
        rows: list[_Row] = []
        for row in split:
            line = row.lines[0]
            if (rows and line.middle - rows[-1].lines[-1].middle < CLOSER * max(usual, line.height)
                    and not self._ruled_off(rows[-1].lines[-1], line)
                    and self._continues(rows[-1], row, over_numbers and len(rows) == 1)):
                rows[-1].lines.append(line)
                for cell, more in zip(rows[-1].cells, row.cells):
                    cell += more
            else:
                rows.append(row)
        return rows

    def _continues(self, above: _Row, row: _Row, names: bool) -> bool:
        both = [(a, b) for a, b in zip(above.cells, row.cells) if a and b]
        if any(is_number(self._cell(a)) and is_number(self._cell(b)) for a, b in both):
            return False
        if not any(row.cells[1:]) or not row.cells[0] and len(both) < 2:
            return True
        if not above.cells[0] and not both:  # the line holding the first cell, set lower
            return True
        return names and not any(is_number(self._cell(cell))
                                 for cell in above.cells + row.cells if cell)

    def _ruled_off(self, above: _Line, below: _Line) -> bool:
        left, right = below.words[0].x0, below.words[-1].x1
        return any(above.middle < y < below.middle and x0 < right and left < x1
                   for y, x0, x1 in self.across)

    def _run(self, lines: list[_Line], start: int) -> tuple[int, list[Span]]:
        """(the end of the lines from `start` that share all their gutters, the
        columns those leave)"""
        columns = lines[start].spans
        end = start + 1
        while end < len(lines) and len(columns) > 1:
            above, line = lines[end - 1], lines[end]
            if line.middle - above.middle > LEAP * max(above.height, line.height):
                break
            wider = _merged(columns + line.spans, _gutter(line.height))
            gutters = _gaps(wider)
            if not all(any(a <= c and d <= b for c, d in gutters) for a, b in _gaps(columns)):
                break
            columns = wider
            end += 1
        return end, columns

    def _aligned(self, lines: list[_Line], sure: bool,
                 after: list[Span]) -> list[tuple[int, int, _Found]]:
        """[(first line, line after the last, table)]. With `sure`, only tables
        that cannot be page columns: every cell is short. `after` has the columns of
        a table right above the lines."""
        found = []
        start = free = 0
        failed = (0, 0)
        while start < len(lines):
            end, columns = self._run(lines, start)
            rows = None
            # A run that is no table does not become one by losing its first line,
            # unless that line was what ended it or hid a column.
            if end > failed[0] or len(columns) > failed[1]:
                rows = self._aligned_rows(lines[start:end], columns, sure)
                failed = (end, len(columns))
                # Text under a drawn line may be between two tables.
                texts = [at for at in range(start + MIN_LINES, end) if len(lines[at].spans) == 1
                         and self._ruled_off(lines[at - 1], lines[at])][:MAX_CUTS]
                while texts and not rows:
                    part = lines[start:texts.pop()]
                    rows = self._aligned_rows(part, self._columns(part), sure)
            if rows:
                # Names wider than their columns may have ended it too early.
                further, columns = self._run(lines, start + 1)
                if further > end:
                    rows = self._aligned_rows(lines[start + 1:further], columns, sure) or rows
            table = rows and self._aligned_table(lines, free, rows, after)
            if table:
                first, last = (lines.index(line) for line in (table[0], table[1]))
                found.append((first, last + 1, table[2]))
                start = free = last + 1
                after = list(table[2].table.edges)
                failed = (0, 0)
            else:
                start += 1
        return found

    def _columns(self, lines: list[_Line]) -> list[Span]:
        columns: list[Span] = []
        for line in lines:
            columns = _merged(columns + line.spans, _gutter(line.height))
        return columns

    def _aligned_rows(self, lines: list[_Line], columns: list[Span], sure: bool,
                      again: bool = True) -> list[_Row] | None:
        """The rows of the table on these lines, which have these columns."""
        if len(lines) < MIN_LINES or len(columns) < 2:
            return None
        rows = self._rows(lines, _borders(columns))
        first, last = self._inner_rows(rows)
        if (first, last) != (0, len(rows)):
            lines = [line for row in rows[first:last] for line in row.lines]
            return self._aligned_rows(lines, self._columns(lines), sure, again)
        if len(rows) < MIN_LINES or not self._is_table(rows, columns, sure):
            return None
        if self._holds_more([row.cells for row in rows]):
            # The names, left above right, say, may part or join the columns below.
            lines = lines[len(rows[0].lines):]
            return again and self._aligned_rows(lines, self._columns(lines), sure, False) or None
        return rows

    def _holds_more(self, rows: list[list[list[Word]]]) -> bool:
        """Whether a column has nothing under its first row, or a cell two values."""
        if not all(any(row[c] for row in rows[1:]) for c in range(len(rows[0]))):
            return True
        for line in (line for row in rows for cell in row for line in _lines(cell)):
            for word, after, space in zip(line.words, line.words[1:], _spaces([line])):
                if space > WIDE * self.space:
                    return True
                # "1 250" is one number. A page of numbers may have no usual space.
                if (space > APART and is_number(word.text) and is_number(after.text)
                        and not re.match(r"\d{3}(?!\d)", after.text)):
                    return True
        return False

    def _aligned_table(self, lines: list[_Line], free: int, rows: list[_Row],
                       after: list[Span]) -> tuple[_Line, _Line, _Found] | None:
        """(first line, last line, table) of these rows, with their names. The table
        above, whose columns are `after`, ends at the line `free`."""
        cells = [row.cells for row in rows]
        numeric = [self._is_numeric([row[c] for row in cells[1:]]) for c in range(len(cells[0]))]
        if (any(numeric) and not all(cells[0]) and not self._corner(cells)
                and not any(is_number(self._cell(cell)) for cell in cells[0])
                and any(cell for cell, is_numeric in zip(cells[0], numeric) if is_numeric)):
            # Names, but not one for each column: which is whose is not sure.
            rows, cells = rows[1:], cells[1:]
        if len(rows) < 2:
            return None
        columns = [(min(word.x0 for word in words), max(word.x1 for word in words))
                   for words in (sum(column, []) for column in zip(*cells))]
        table = self._table(columns, cells)
        top, bottom = rows[0].lines[0], rows[-1].lines[-1]
        below = [[text for text in column if text] for column in zip(*table.rows)]
        # Words above nothing but numbers are names, whatever is above them.
        sure = table.header and any(len(texts) >= MIN_LINES and all(map(is_number, texts))
                                    for texts in below)
        # A table right above with two of these columns may be the start of this one.
        shared = sum(any(_same_columns([old], [new]) for old in after) for new in columns)
        above = lines[0 if shared > 1 else free:lines.index(top)]
        names = self._names_above(above, rows, columns, sure)
        if table.header and (names is not None or len(set(table.header)) < len(columns)
                             or self._names_further_up(above, rows, columns)
                             or after and not sure and (_same_columns(after, columns)
                                                        or lines[free] is top)):
            # A page header, or any row of a table cut in two by one odd line.
            table = replace(table, header=[], rows=[table.header, *table.rows])
        if names and lines.index(top) > free:
            top = lines[lines.index(top) - 1]
            table = replace(table, header=names)
        return top, bottom, _Found(table, columns[0][0], top.middle - top.height / 2,
                                   columns[-1][1], bottom.middle + bottom.height / 2,
                                   median(_distances(rows)))

    def _names_above(self, above: list[_Line], rows: list[_Row],
                     columns: list[Span], sure: bool) -> list[str] | None:
        """The names on the line above the rows, by their order; [] if something
        above looks like a part of the table but is not surely its names; else None.
        With `sure`, words above numbers, only the next line can say otherwise."""
        near = NEAR * max(rows[0].lines[0].height, *_distances(rows))

        def part(above: list[_Line], below: _Line) -> int | None:
            """The nearest line that has cells over these columns; lines of one cell
            between are a title, or the rest of a longer cell."""
            for at in range(len(above) - 1, -1, -1):
                line = above[at]
                apart = below.middle - line.middle
                if apart > near and not (apart < LEAP * line.height
                                         and self._ruled_off(line, below)):
                    return None
                start, end = line.spans[0]
                if (len(line.spans) > 1 and end > columns[0][0] and start < columns[-1][1]
                        or len(self._parts(line)) == len(columns)):
                    return None if sure and self._is_sentence(line) else at
                if not self._is_title(line, below.words[0].text, apart, columns):
                    return at
                if sure:
                    return None
                below = line
            return None

        at = part(above, rows[0].lines[0])
        if at is None:
            return None
        if at == len(above) - 1 and part(above[:at], above[at]) is None:
            return self._by_order(above[at], rows, columns)
        return []

    def _is_title(self, line: _Line, below: str, apart: float, columns: list[Span]) -> bool:
        """Whether a line of one cell can be a title. Else it may be a part of names or
        of a row on several lines: it starts to the right of the table's left side and
        is not in the middle, or it and the word below are "Garden table", "with"."""
        start, end = line.words[0].x0, line.words[-1].x1
        left, right = columns[0][0], columns[-1][1]
        if start > left + EDGES and abs(start + end - left - right) / 2 > EDGES:
            return False
        return end > columns[1][0] or line.words[-1].text[-1] in ".:" or not (
            line.words[0].text[0].islower()
            or below[:1].islower() and apart < WRAPPED * line.height)

    def _is_sentence(self, line: _Line) -> bool:
        """Whether a cell of it is one: "-m media    The kind of paper to print on." """
        cells = _split(line.words, _borders(line.spans))
        texts = [self._cell(cell) for cell in cells]
        return any(_words_in(text) > SHORT_CELL and text.endswith(".") for text in texts)

    def _parts(self, line: _Line) -> list[Span]:
        """Where it has words, parted at spaces that are wider than usual."""
        return _merged([(word.x0, word.x1) for word in line.words],
                       WIDE * self.space * line.height)

    def _names_further_up(self, above: list[_Line], rows: list[_Row],
                          columns: list[Span]) -> bool:
        """Whether one of the two lines above may be the names, too far up to be sure:
        after an empty row, or a line such as "All prices in rupees"."""
        below, step = rows[0].lines[0], max(_distances(rows))
        for line in reversed(above[-2:]):
            if below.middle - line.middle > max(LEAP * line.height, FAR * step):
                return False
            if self._by_order(line, rows, columns):
                return True
            below = line
        return False

    def _by_order(self, line: _Line, rows: list[_Row], columns: list[Span]) -> list[str]:
        """The words on the line as the names of these columns, or []"""
        spans = self._parts(line)
        cells = _split(line.words, _borders(spans))
        texts = [self._cell(cell) for cell in cells]
        if (len(spans) != len(columns) or not self._names(cells) or len(set(texts)) < len(texts)
                or len(columns) == 2 and not self._over_numbers([cells, *(r.cells for r in rows)])):
            return []
        # Each is nearer to its own column than to those beside it.
        (left, right), (last_left, last_right) = columns[0], columns[-1]
        starts = [left - max(right - left, WIDER * line.height), *(x for _, x in columns)]
        ends = [*(x for x, _ in columns[1:]),
                last_right + max(last_right - last_left, WIDER * line.height)]
        fits = all(start < sum(span) / 2 < end for span, start, end in zip(spans, starts, ends))
        return texts if fits else []

    def _inner_rows(self, rows: list[_Row]) -> tuple[int, int]:
        """(first row, row after the last) without what is above the names and what
        stands apart."""
        first, last = _between_gaps(rows)
        for skip in (first + 1, first + 2):  # a title, or a name over several columns
            if (last > skip + 2 and all(not all(row.cells) for row in rows[first:skip])
                    and self._names(rows[skip].cells)
                    and len({self._cell(cell) for cell in rows[skip].cells})
                    == len(rows[skip].cells)):
                first = skip
                break
        # A line under the table, unless it looks like a row whose cells are empty.
        while last > first and not any(rows[last - 1].cells[1:]):
            distances = _distances(rows[first:last]) or [0]
            text = self._cell(rows[last - 1].cells[0])
            if (_words_in(text) <= SHORT_CELL and re.search(r"\w", text)
                    and distances[-1] <= EVEN * median(distances)):
                break
            last -= 1
        return first, last

    def _over_numbers(self, rows) -> bool:
        return any(self._is_numeric([row[c] for row in rows[1:]]) for c in range(len(rows[0])))

    def _is_table(self, rows: list[_Row], columns: list[Span], sure: bool) -> bool:
        if sum(sum(map(bool, row.cells)) > 1 for row in rows) < FILLED * len(rows):
            return False
        numeric = short = 0
        borders = _borders(columns)
        lines = [_split(line.words, borders) for row in rows for line in row.lines]
        for c, span in enumerate(columns):
            cells = [cells[c] for cells in lines if cells[c]]
            is_short = median(_words_in(self._cell(cell)) for cell in cells) <= SHORT_CELL
            is_numeric = self._is_numeric([row.cells[c] for row in rows[1:]])
            if sure and not is_short:
                return False
            if not is_short and _is_running([self._cell(line[c]) for line in lines
                                             if line[c] and (line[0] or not c)],
                                            [_fill(cell, span) for cell in cells]):
                return False
            if c:
                if not is_numeric and not _is_lined_up(cells):
                    return False
                numeric += is_numeric
                short += is_short
        if len(columns) == 2 and all(_MARKER.fullmatch(self._cell(row.cells[0]))
                                     for row in rows if row.cells[0]):
            return False  # a numbered list
        if numeric:
            return True
        return (len(columns) > 2 and short > 0 and not self._drawn_down(rows)
                and not all(_is_running([self._cell(line[c]) for line in lines if line[c]],
                                        [_fill(line[c], span) for line in lines if line[c]], 2)
                            for c, span in enumerate(columns)))

    def _drawn_down(self, rows: list[_Row]) -> bool:
        """Whether the file draws the cells column after column, as it does for
        lists set side by side."""
        down = across = 0
        for above, below in zip(rows, rows[1:]):
            for c, (cell, under) in enumerate(zip(above.cells, below.cells)):
                beside = above.cells[c + 1] if c + 1 < len(above.cells) else None
                if cell and under and beside:
                    at, next_down, next_across = (self.order[id(words[0])]
                                                  for words in (cell, under, beside))
                    if at < next_down < next_across:
                        down += 1
                    else:
                        across += 1
        return down > across

    # ---------- Page columns ----------

    def _page_columns(self, items: list) -> tuple[int, int, float] | None:
        """(first item, item after the last, where to cut) of the longest part
        with prose on both sides of one empty strip."""
        best, most = None, MIN_LINES - 1
        seen: list[tuple[int, int, float, float]] = []
        spans = [item.spans for item in items]
        for at, item in enumerate(items):
            for gap in _gaps(spans[at]) if isinstance(item, _Line) else ():
                if any(i <= at < j and a < gap[1] and gap[0] < b for i, j, a, b in seen):
                    continue
                first, last, strip = at, at + 1, gap
                while last < len(items) and (narrower := _through(strip, spans[last])):
                    strip, last = narrower, last + 1
                while first and (narrower := _through(strip, spans[first - 1])):
                    strip, first = narrower, first - 1
                seen.append((first, last, *strip))
                cut = sum(strip) / 2
                # A date on the right, say, above both columns is not in them.
                while (first < at and spans[first][0][0] > cut and items[first + 1].middle
                       - items[first].middle > _ABOVE_COLUMNS * item.height):
                    first += 1
                both = sum(isinstance(item, _Line) and item.words[0].x0 < cut < item.words[-1].x1
                           for item in items[first:last])
                if both > most and self._is_prose_beside(items[first:last], cut):
                    best, most = (first, last, cut), both
        return best

    def _is_prose_beside(self, items: list, cut: float) -> bool:
        words = [word for item in items if isinstance(item, _Line) for word in item.words]
        for side in ([w for w in words if w.x0 < cut], [w for w in words if w.x0 >= cut]):
            lines = _lines(side)
            if len(lines) < MIN_LINES:
                return False
            span = (min(word.x0 for word in side), max(word.x1 for word in side))
            texts = [self._cell(line.words) for line in lines]
            fills = [_fill(line.words, span) for line in lines]
            # Sentences fill their lines; code and lists do not.
            if (span[1] - span[0] < _NARROWEST * self.width or median(fills) < _LINES_FILLED
                    or not _is_lined_up([line.words for line in lines], _STARTS_ALIKE)
                    or not _is_running(texts, fills, 2)):
                return False
        return True

    # ---------- All together ----------

    def read(self, items: list, columns: int) -> list[Block]:
        """The blocks of a part of the page, which may have that many page columns."""
        found = self._page_columns(items) if columns > 1 else None
        if not found:
            return self._blocks(items)
        first, last, cut = found
        blocks = self.read(items[:first], columns)
        for left in (True, False):
            words = [word for item in items[first:last] if isinstance(item, _Line)
                     for word in item.words if (word.x0 < cut) == left]
            tables = [item for item in items[first:last] if isinstance(item, _Found)
                      and (item.x0 < cut) == left]
            blocks += self.read(_in_order(_lines(words), tables), columns - 1)
        return blocks + self.read(items[last:], columns)

    def with_tables(self, items: list, sure: bool) -> list:
        """The items, the lines of each aligned table replaced by it."""
        result: list = []
        lines: list[_Line] = []

        def add_lines():
            at = 0
            after = list(result[-1].table.edges) if result else []
            for start, end, found in self._aligned(lines, sure, after):
                result.extend(lines[at:start])
                result.append(found)
                at = end
            result.extend(lines[at:])
            lines.clear()

        for item in items:
            if isinstance(item, _Line):
                lines.append(item)
            else:
                add_lines()
                result.append(item)
        add_lines()
        return result

    def _blocks(self, items: list) -> list[Block]:
        blocks: list[Block] = []
        words: list[Word] = []
        above = None
        for item in [*self.with_tables(items, sure=False), None]:
            if isinstance(item, _Line):
                words += item.words
            else:
                if words:
                    blocks.append(Text(self._text(words)))
                    words = []
                if item:
                    table = replace(item.table, caption=self._caption(above, item))
                    if table.header and not item.step and self._has_names(above, item):
                        table = replace(table, header=[], rows=[table.header, *table.rows])
                    blocks.append(table)
            above = item
        return blocks

    def _has_names(self, above, found: _Found) -> bool:
        """Whether the names may stand over the lines drawn around the table."""
        return (isinstance(above, _Line) and found.top - above.middle < LEAP * above.height
                and ":" not in self._cell(above.words)
                and bool(self._by_order(above, [], list(found.table.edges))))

    def _caption(self, above, found: _Found) -> str:
        """The line right above the table, unless it is the middle of a sentence or
        may be a row, or a part of one, that is not in the table."""
        if not isinstance(above, _Line) or found.top - above.middle > LEAP * above.height:
            return ""
        table, apart = found.table, found.top + above.height / 2 - above.middle
        text = self._cell(above.words)
        # Without names, a line as near as the rows are may be one of them.
        if found.step and (
                not self._is_title(above, (table.header or table.rows[0])[0], apart, table.edges)
                or not table.header and (
                    len(above.spans) > 1 or len(self._parts(above)) == len(table.edges)
                    or apart <= EVEN * found.step and not text.endswith((":", "：")))):
            return ""
        return "" if len(text) > CAPTION or text[0].islower() else text


def _in_order(lines: list[_Line], tables: list[_Found]) -> list:
    return sorted([*lines, *tables], key=lambda item: item.middle)


def _split(words: list[Word], borders: list[float]) -> list[list[Word]]:
    cells: list[list[Word]] = [[] for _ in range(len(borders) + 1)]
    for word in words:
        cells[bisect_right(borders, _center(word))].append(word)
    return cells


def _gaps(spans: list[Span]) -> list[Span]:
    return [(a[1], b[0]) for a, b in zip(spans, spans[1:])]


def _borders(columns: list[Span]) -> list[float]:
    return [(a + b) / 2 for a, b in _gaps(columns)]


def _through(strip: Span, spans: list[Span]) -> Span | None:
    """The widest part of the strip that has none of the spans in it."""
    left, right = strip
    free, at = [], left
    for start, end in spans:
        if end > left and start < right:
            free.append((at, start))
            at = max(at, end)
    free.append((at, right))
    widest = max(free, key=lambda part: part[1] - part[0])
    return widest if widest[1] - widest[0] >= GUTTER else None


def _fill(words: list[Word], span: Span) -> float:
    return ((max(word.x1 for word in words) - min(word.x0 for word in words))
            / ((span[1] - span[0]) or 1))


def _is_running(texts: list[str], fills: list[float], least: int = SHORT_CELL) -> bool:
    """Whether these lines are sentences that go on from line to line: many start
    with a small letter. Scripts without them must fill the lines instead."""
    if len(texts) < MIN_LINES or median(map(_words_in, texts)) <= least:
        return False
    cased = [text for text in texts
             if text[0].lower() != text[0].upper() or text[0].isdigit()]
    if 2 * len(cased) >= len(texts):
        return sum(text[0].islower() for text in cased) >= _SMALL_STARTS * len(texts)
    return not any(map(is_number, texts)) and median(fills) >= _FULL_LINES


def _is_lined_up(cells: list[list[Word]], share: float = MOSTLY) -> bool:
    """Whether most cells start, end or are centred at the same place."""
    boxes = [(min(word.x0 for word in cell), max(word.x1 for word in cell)) for cell in cells]
    for places in ([a for a, _ in boxes], [b for _, b in boxes], [(a + b) / 2 for a, b in boxes]):
        places.sort()
        most = max(bisect_right(places, place + SNAP) - at for at, place in enumerate(places))
        if most >= share * len(places):
            return True
    return False


def _distances(rows: list[_Row]) -> list[float]:
    return [below.lines[0].middle - above.lines[-1].middle for above, below in zip(rows, rows[1:])]


def _between_gaps(rows: list[_Row]) -> tuple[int, int]:
    """(first row, row after the last) without what stands apart from the rows: a
    page header above them, or another table below."""
    gaps = [(below.lines[0].middle - below.lines[0].height / 2)
            - (above.lines[-1].middle + above.lines[-1].height / 2)
            for above, below in zip(rows, rows[1:])]
    if len(gaps) < 2:
        return 0, len(rows)
    usual = median(gaps) if len(gaps) > 2 else min(gaps)
    height = rows[0].lines[0].height

    def is_apart(gap: float, times: float, heights: float) -> bool:
        return gap > max(times * usual, usual + heights * height)

    # Names may stand a little apart from the first row.
    first = int(is_apart(gaps[0], *_NAMES_APART))
    for at, gap in enumerate(gaps[first + 1:], first + 2):
        if is_apart(gap, *_TABLES_APART):
            return first, at
    return first, len(rows)


# ---------- Drawn lines ----------

Segment = tuple[float, float, float]  # where it is, then from and to


def _joined(segments: list[Segment]) -> list[Segment]:
    """Lines within SNAP of each other as one, and those that touch as one."""
    found: list[Segment] = []
    group: list[Segment] = []

    def add_group():
        if group:
            at = sum(segment[0] for segment in group) / len(group)
            found.extend((at, *span) for span in _merged([s[1:] for s in group], SNAP))

    for segment in sorted(segments):
        if group and segment[0] - group[0][0] > SNAP:
            add_group()
            group = []
        group.append(segment)
    add_group()
    return found


def _segments(rules: list[Rule]) -> tuple[list[Segment], list[Segment]]:
    """(horizontal, vertical); a box is its four sides."""
    across, down = [], []
    for x0, top, x1, bottom in rules:
        flat, narrow = bottom - top < THIN, x1 - x0 < THIN
        if flat and not narrow:
            across.append(((top + bottom) / 2, x0, x1))
        elif narrow and not flat:
            down.append(((x0 + x1) / 2, top, bottom))
        elif not flat:
            across += [(top, x0, x1), (bottom, x0, x1)]
            down += [(x0, top, bottom), (x1, top, bottom)]
    return _joined(across), _joined(down)


def _connected(across: list[Segment], down: list[Segment]):
    """The lines in groups that touch: [(horizontal, vertical)]"""
    parent = list(range(len(across) + len(down)))

    def root(at: int) -> int:
        while parent[at] != at:
            parent[at] = at = parent[parent[at]]
        return at

    for j, (x, top, bottom) in enumerate(down, len(across)):
        for i, (y, x0, x1) in enumerate(across):
            if x0 - SNAP <= x <= x1 + SNAP and top - SNAP <= y <= bottom + SNAP:
                parent[root(i)] = root(j)
    groups: dict[int, tuple[list, list]] = {}
    for at, segment in enumerate([*across, *down]):
        groups.setdefault(root(at), ([], []))[at >= len(across)].append(segment)
    return groups.values()


@dataclass
class _Grid:
    xs: list[float]
    ys: list[float]
    first: dict[tuple[int, int], tuple[int, int]]  # cell to the first of those merged with it

    def area(self) -> float:
        return (self.xs[-1] - self.xs[0]) * (self.ys[-1] - self.ys[0])

    def cell(self, x: float, y: float) -> tuple[int, int]:
        row = min(max(bisect_right(self.ys, y) - 1, 0), len(self.ys) - 2)
        column = min(max(bisect_right(self.xs, x) - 1, 0), len(self.xs) - 2)
        return self.first[row, column]


def _places(values: list[float]) -> list[float]:
    found: list[float] = []
    for value in sorted(values):
        if not found or value - found[-1] > SNAP:
            found.append(value)
    return found


def _grid(across: list[Segment], down: list[Segment]) -> _Grid | None:
    """The cells between these lines, if at least 2 x 2. A table open at its sides
    ends where its lines do."""
    if not across or not down:
        return None
    xs = _places([x for x, _, _ in down] + [min(s[1] for s in across), max(s[2] for s in across)])
    ys = _places([y for y, _, _ in across] + [min(s[1] for s in down), max(s[2] for s in down)])
    columns, rows = len(xs) - 1, len(ys) - 1
    if columns < 2 or rows < 2 or columns * rows > MAX_GRID:
        return None

    def walls(segments: list[Segment], places: list[float], others: list[float]):
        """{(line, place between two others)} where one is drawn"""
        drawn = set()
        for at, start, end in segments:
            line = min(range(len(places)), key=lambda i: abs(places[i] - at))
            for between, (a, b) in enumerate(zip(others, others[1:])):
                # Under a few words of a cell it is an underline.
                if start - SNAP <= a and b <= end + SNAP:
                    drawn.add((line, between))
        return drawn

    upright, level = walls(down, xs, ys), walls(across, ys, xs)
    first: dict[tuple[int, int], tuple[int, int]] = {}
    for start in ((r, c) for r in range(rows) for c in range(columns)):
        if start in first:
            continue
        first[start] = start
        waiting = [start]
        while waiting:
            r, c = waiting.pop()
            for cell, wall in (((r, c + 1), (c + 1, r) in upright), ((r, c - 1), (c, r) in upright),
                               ((r + 1, c), (r + 1, c) in level), ((r - 1, c), (r, c) in level)):
                if (not wall and 0 <= cell[0] < rows and 0 <= cell[1] < columns
                        and cell not in first):
                    first[cell] = start
                    waiting.append(cell)
    return _Grid(xs, ys, first)


# ---------- Pages ----------

def page_blocks(words: list[Word], rules: list[Rule], width: float) -> list[Block]:
    """What is on a page, from top to bottom. The words come as the file draws them."""
    page = _Page(words, rules, width)
    tables, rest = page.ruled(words)
    items = page.with_tables(_in_order(_lines(rest), tables), sure=True)
    return page.read(items, MAX_PAGE_COLUMNS)


def _same_columns(before, after) -> bool:
    """Whether each column starts, ends or is centred at the same place."""
    return len(before) == len(after) > 0 and all(
        min(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(sum(a) - sum(b)) / 2) <= EDGES
        for a, b in zip(before, after))


def _may_be_names(texts: list[str]) -> bool:
    """Whether these cells can be the names of the columns."""
    return (all(texts) and not any(is_number(text) or _DASH.fullmatch(text) for text in texts)
            and not texts[0].endswith((":", "：")) and max(map(_words_in, texts)) <= _NAME)


def _may_be_other_names(texts: list[str]) -> bool:
    """Whether these cells may be the names of another table, though not surely
    names: also with a year, an empty cell or a colon. A dash or a number is a row's."""
    return (not any(_DASH.fullmatch(text) or is_number(text) and not _YEAR.fullmatch(text)
                    for text in texts) and max(map(_words_in, texts)) <= _NAME)


def _page_number(line: str, page: int) -> tuple[str, int | None]:
    """(the line with "#" for its page number, that number) on this page of the file"""
    match = _PAGE_NUMBER.search(line)
    if not match:
        return line, None
    alone, of, named, named_of = match.groups()
    number, of = int(alone or named), of or named_of
    if of and not number <= int(of) <= MOST_PAGES or (
            alone and not of and abs(number - page) > PAGES_OFF):
        return line, None  # "101" is a room, say
    total = f"/{of}" if of else ""
    return f"{line[:match.start()]}#{total}{line[match.end():]}", number


def _is_margin(lines: list[str], page: int, before: list[str]) -> bool:
    """Whether the text at an end of this page is only its running header or footer:
    a page number, or one or two lines that the page before has there too."""
    if len(lines) > 2 or len(lines) != len(before):
        return False
    for line, other in zip(lines, before):
        text, number = _page_number(line, page)
        text_before, number_before = _page_number(other, page - 1)
        # "Room 102" after "Room 101" is another heading, not another page number.
        if line != other and not (number and number_before and text == text_before
                                  and number == number_before + 1):
            return False
    return True


def join_pages(pages: Pages) -> Pages:
    """A table that goes on from the page before takes its names and caption."""
    texts = [[line for block in blocks if isinstance(block, Text)
              for line in block.text.splitlines()] for _, blocks in pages]

    def is_footer(at: int, text: Text) -> bool:
        """Whether the next page has it too, maybe drawn before its last lines."""
        lines = text.text.splitlines()
        after = texts[at + 1] if at + 1 < len(pages) else []
        return any(_is_margin(after[i:i + len(lines)], pages[at][0] + 1, lines)
                   for i in range(len(after)))

    joined: Pages = []
    before: Table | None = None  # the table that the page before ends with
    seen: Table | None = None  # the last one on any page before
    for at, (number, blocks) in enumerate(pages):
        blocks = [replace(block, caption="") if isinstance(block, Table)
                  and _is_page_number(block.caption, number) else block for block in blocks]
        first = 0
        if at and len(blocks) > 1 and isinstance(blocks[0], Text):
            lines = blocks[0].text.splitlines()
            above = texts[at - 1][:len(lines)]
            # The first page often has no number.
            first = int(_is_margin(lines, number, above) or _is_page_number(blocks[0].text, number)
                        and not any(_page_number(line, number - 1)[1] for line in above))
        table = blocks[first] if blocks else None
        if seen and isinstance(table, Table):
            rows = [table.header, *table.rows] if table.header else table.rows
            goes_on = before and _same_columns(before.edges, table.edges)
            if goes_on and rows[0] == before.header:
                blocks[first] = replace(table, header=before.header, rows=rows[1:],
                                        caption=before.caption)
            elif goes_on and not _may_be_other_names(rows[0]):
                blocks[first] = replace(table, header=before.header, rows=rows,
                                        caption=before.caption)
            elif len(table.edges) == len(seen.edges) and rows[0] != seen.header:
                # Names of another table, or the next row: it is not clear which.
                blocks[first] = replace(table, header=[], rows=rows)
        last = len(blocks) - 1
        if last > 0 and isinstance(blocks[last], Text) and is_footer(at, blocks[last]):
            last -= 1
        before = blocks[last] if blocks and isinstance(blocks[last], Table) else None
        seen = next((block for block in reversed(blocks) if isinstance(block, Table)), seen)
        joined.append((number, blocks))
    return joined


def _is_page_number(text: str, page: int) -> bool:
    return re.fullmatch(r"\W*#(/\d+)?\W*", _page_number(text, page)[0]) is not None


def _is_numeric(texts) -> bool:
    """Mostly numbers; a cell of only marks ("-") says nothing."""
    texts = [text for text in texts if re.search(r"\w", text)]
    return len(texts) > 1 and sum(map(is_number, texts)) >= MOSTLY * len(texts)
