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
CAPTION = 200  # characters
CLOSER = 0.8  # of the usual row distance: a line this close belongs to the row above
# Boxes around paragraphs are not a table, in words:
_BIG_CELL = 60  # one cell this long that holds most of the text
_LONG_CELLS = 25  # the median cell
_NAME = 15  # the longest name of a column

# 1,250.00  -5%  (300)  $5  Rs 450  NPR 20  10 GB  2026-03-12  10:30
_NUMBER = re.compile(r"[^\w]*(?:(?:[A-Z]{3}|Rs|रु|रू)\.?\s?)?[^\w]*\d[\d.,'’\s/:–—-]*"
                     r"(?:[^\W\d]{1,3}\.?)?[^\w]*")
_MARKER = re.compile(r"\(?\w{1,4}[.)]|\W")  # 1.  a)  (iv)  •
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


@dataclass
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


class _Page:
    def __init__(self, words: list[Word], rules: list[Rule], width: float):
        self.width = width
        self.order = {id(word): at for at, word in enumerate(words)}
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
        rows: list[list[list[Word]]] = []
        for r in range(len(grid.ys) - 1):
            row = [cells.get((r, c), []) for c in range(len(grid.xs) - 1)]
            if any(row):
                rows += self._stacked(row, grid) or [row]
        used = [c for c in range(len(grid.xs) - 1) if any(row[c] for row in rows)]
        rows = [[row[c] for c in used] for row in rows]
        columns = [(grid.xs[c], grid.xs[c + 1]) for c in used]
        above: list[Word] = []
        if len(rows) > 2 and rows[0][0] and not any(rows[0][1:]) and self._names(rows[1]):
            above = rows.pop(0)[0]
        if len(used) < 2 or len(rows) < 2:
            return None
        return (columns, rows), above

    def _stacked(self, row: list[list[Word]], grid: _Grid) -> list[list[list[Word]]]:
        """The rows inside a row whose lines are not drawn: two columns or more
        have as many lines, and one of them is all numbers. Else []."""
        lines = [_lines(cell) for cell in row]
        counts = Counter(len(cell) for cell in lines if len(cell) > 1)
        numbers = {len(cell) for cell in lines if len(cell) > 1
                   and all(is_number(self._cell(line.words)) for line in cell)}
        if not any(counts[count] > 1 for count in numbers):
            return []
        whole = _lines([word for cell in row for word in cell])
        return [found.cells for found in self._rows(whole, grid.xs[1:-1])]

    def _names(self, row: list[list[Word]]) -> bool:
        """Whether these cells can be the names of the columns."""
        texts = [self._cell(cell) for cell in row]
        return (all(texts) and not any(map(is_number, texts))
                and not texts[0].endswith((":", "：")) and max(map(_words_in, texts)) <= _NAME)

    def _table(self, columns: list[Span], rows: list[list[list[Word]]]) -> Table:
        named = len(rows) > 1 and (self._names(rows[0]) or self._corner(rows))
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
        """Mostly numbers; a cell of only marks ("-") says nothing."""
        texts = [text for text in map(self._cell, cells) if re.search(r"\w", text)]
        return len(texts) > 1 and sum(map(is_number, texts)) >= 0.6 * len(texts)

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
        rows: list[_Row] = []
        for row in split:
            line = row.lines[0]
            if (rows and line.middle - rows[-1].lines[-1].middle < CLOSER * max(usual, line.height)
                    and not self._ruled_off(rows[-1].lines[-1], line)
                    and self._continues(rows[-1], row, len(rows) == 1)):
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
        if not row.cells[0] or not any(row.cells[1:]):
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
            if line.middle - above.middle > 4 * max(above.height, line.height):
                break
            wider = _merged(columns + line.spans, _gutter(line.height))
            gutters = _gaps(wider)
            if not all(any(a <= c and d <= b for c, d in gutters) for a, b in _gaps(columns)):
                break
            columns = wider
            end += 1
        return end, columns

    def _aligned(self, lines: list[_Line], sure: bool) -> list[tuple[int, int, _Found]]:
        """[(first line, line after the last, table)]. With `sure`, only tables
        that cannot be page columns: every cell is short."""
        found = []
        start = 0
        after: list[Span] = []  # the columns of the table that ended at `start`
        failed = (0, 0)
        while start < len(lines):
            end, columns = self._run(lines, start)
            table = None
            # A run that is no table does not become one by losing its first line,
            # unless that line was what ended it or hid a column.
            if end > failed[0] or len(columns) > failed[1]:
                table = self._aligned_table(lines, start, end, columns, sure, after)
                failed = (end, len(columns))
            if table:
                found.append(table)
                start, after = table[1], list(table[2].table.edges)
            else:
                start += 1
        return found

    def _aligned_table(self, lines, start, end, columns, sure, after):
        if end - start < MIN_LINES or len(columns) < 2:
            return None
        rows = self._rows(lines[start:end], [(a + b) / 2 for a, b in _gaps(columns)])
        first, last = self._inner_rows(rows)
        if (first, last) != (0, len(rows)):
            start += sum(len(row.lines) for row in rows[:first])
            end = start + sum(len(row.lines) for row in rows[first:last])
            columns = []
            for line in lines[start:end]:
                columns = _merged(columns + line.spans, _gutter(line.height))
            return self._aligned_table(lines, start, end, columns, sure, after)
        if len(rows) < MIN_LINES or not self._is_table(rows, columns, sure):
            return None
        cells = [row.cells for row in rows]
        table = self._table(columns, cells)
        if table.header and (len(set(table.header)) < len(columns) or (
                _same_columns(after, columns) and not self._over_numbers(cells))):
            # A page header, or any row of a table cut in two by one odd line.
            table = replace(table, header=[], rows=[table.header, *table.rows])
        top, bottom = lines[start], lines[end - 1]
        return start, end, _Found(table, columns[0][0], top.middle - top.height / 2,
                                  columns[-1][1], bottom.middle + bottom.height / 2)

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
                    and distances[-1] <= 1.1 * median(distances)):
                break
            last -= 1
        return first, last

    def _over_numbers(self, rows) -> bool:
        return any(self._is_numeric([row[c] for row in rows[1:]]) for c in range(len(rows[0])))

    def _is_table(self, rows: list[_Row], columns: list[Span], sure: bool) -> bool:
        if sum(sum(map(bool, row.cells)) > 1 for row in rows) < 0.5 * len(rows):
            return False
        numeric = short = 0
        borders = [(a + b) / 2 for a, b in _gaps(columns)]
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
                       - items[first].middle > 1.5 * item.height):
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
            if (span[1] - span[0] < 0.15 * self.width or median(fills) < 0.7 or not _is_lined_up(
                    [line.words for line in lines], share=0.5)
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
            for start, end, found in self._aligned(lines, sure):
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
                    blocks.append(replace(item.table, caption=self._caption(above, item)))
            above = item
        return blocks

    def _caption(self, above, found: _Found) -> str:
        """The line right above the table, unless it is the middle of a sentence."""
        if not isinstance(above, _Line) or found.top - above.middle > 4 * above.height:
            return ""
        text = self._cell(above.words)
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
    cased = [text for text in texts if text[0].lower() != text[0].upper()]
    if 2 * len(cased) >= len(texts):
        return sum(text[0].islower() for text in cased) >= 0.3 * len(texts)
    return not any(map(is_number, texts)) and median(fills) >= 0.8


def _is_lined_up(cells: list[list[Word]], share: float = 0.6) -> bool:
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
    # Names may stand a little apart from the first row.
    first = int(gaps[0] > max(3 * usual, usual + 1.5 * height))
    for at, gap in enumerate(gaps[first + 1:], first + 2):
        if gap > max(2 * usual, usual + 0.8 * height):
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
                if start - SNAP <= (a + b) / 2 <= end + SNAP:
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


def _is_named(table: Table) -> bool:
    """Whether its names are surely names: words above a column of numbers."""
    return any(len(texts) > 1 and sum(map(is_number, texts)) >= 0.6 * len(texts)
               for column in zip(*table.rows)
               for texts in [[text for text in column if text]])


def _mark(line: str) -> str:
    return re.sub(r"\d+", "#", line)


def _is_margin(text: str, pages: list[list[str]], at: int, end: int) -> bool:
    """Whether the text at an end of a page is only its running header or footer:
    one or two lines that a neighbouring page has there too, but for their numbers."""
    lines = text.splitlines()
    near = [pages[i][-len(lines):] if end else pages[i][:len(lines)]
            for i in (at - 1, at + 1) if 0 <= i < len(pages)]
    return len(lines) <= 2 and any([*map(_mark, lines)] == [*map(_mark, other)] for other in near)


def join_pages(pages: Pages) -> Pages:
    """A table that goes on from the page before takes its names and caption."""
    texts = [[line for block in blocks if isinstance(block, Text)
              for line in block.text.splitlines()] for _, blocks in pages]
    joined: Pages = []
    before: Table | None = None  # the table that the page before ends with
    for at, (number, blocks) in enumerate(pages):
        blocks = list(blocks)
        first = 0
        if len(blocks) > 1 and isinstance(blocks[0], Text) and _is_margin(
                blocks[0].text, texts, at, 0):
            first = 1
        table = blocks[first] if blocks else None
        if (before and isinstance(table, Table) and _same_columns(before.edges, table.edges)
                and (table.header == before.header or not _is_named(table) or not table.header)):
            rows = [table.header, *table.rows] if table.header else table.rows
            if before.header and rows[0] == before.header:
                rows = rows[1:]
            blocks[first] = replace(table, header=before.header, rows=rows, caption=before.caption)
        last = len(blocks) - 1
        if last > 0 and isinstance(blocks[last], Text) and _is_margin(
                blocks[last].text, texts, at, 1):
            last -= 1
        before = blocks[last] if blocks and isinstance(blocks[last], Table) else None
        joined.append((number, blocks))
    return joined
