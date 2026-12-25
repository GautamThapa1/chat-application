"""Made-up tables with known cells, set as PDF writers set them, and what a table
found in one got wrong; also of several pages.
python -m tests.rag.random_tables <how many> <seed> [pages]"""

from __future__ import annotations

import random
import sys
from collections import Counter
from typing import NamedTuple

from backend.rag.blocks import Table
from backend.rag.layout import Rule, Word, join_pages, page_blocks

SIZE = 10
_NARROW, _WIDE = set("iljtfr.,:'- "), set("mwMWOQ")
_SYLLABLES = ("ba", "be", "do", "fi", "ga", "hu", "ka", "le", "mi", "no", "pu", "ra", "si",
              "te", "vo", "wa", "zu")
LINES = ("all", "all", "columns", "names", "first column", "rows", "box", "none", "none", "none")


# A row found as several, or a name with its first line above the table: nothing is
# under another name. The first row of a table without names may be taken for them.
ALLOWED = {"split", "half a name", "first row as names"}


class Made(NamedTuple):
    words: list[Word]
    rules: list[Rule]
    names: list[str]  # none: a table without them
    rows: list[list[str]]
    lines: str  # one of LINES


def _width(text: str) -> float:
    return SIZE * sum(0.28 if c in _NARROW else 0.8 if c in _WIDE else 0.52 for c in text)


class Part(NamedTuple):
    """What one page has of a table: its own, or more of the one before."""
    words: list[Word]
    rules: list[Rule]
    names: list[str]  # of its columns, on this page or an earlier one
    rows: list[list[str]]
    named: bool  # the names are on this page
    heading: str  # its own, or that of the table that goes on; "" for none


class Style(NamedTuple):
    lines: str
    padding: float
    widths: list[float]
    xs: list[float]
    beside: list[str]
    name_beside: list[str]
    leading: float
    between: float
    set_at: str


class _Maker:
    def __init__(self, seed):
        self.random = random.Random(seed)
        self.seen: set[str] = set()

    def new(self, make) -> str:
        """Every word is used once, so its place shows which cell it came from."""
        while (text := make()) in self.seen:
            pass
        self.seen.add(text)
        return text

    def word(self, capital=False) -> str:
        r = self.random
        text = self.new(lambda: "".join(r.choices(_SYLLABLES, k=r.randint(1, 4)))
                        + r.choice(("", "n", "s", "r")))
        return text.capitalize() if capital else text

    def number(self) -> str:
        r = self.random
        return self.new(lambda: r.choice(("{:.0f}", "{:.0f}", "{:,.2f}", "{:.1f}%")).format(
            r.choice((9, 90, 900, 90_000)) * r.random() + 1))

    def cell(self, kind: str) -> str:
        r = self.random
        if kind == "number" or kind == "mixed" and r.random() < 0.7:
            return self.number()
        most = {"word": 1, "mixed": 1, "words": 3, "long": 14}[kind]
        return " ".join(self.word(not i) for i in range(r.randint(1, most)))

    def wrapped(self, text: str, width: float) -> list[str]:
        lines = [""]
        for word in text.split():
            if lines[-1] and _width(f"{lines[-1]} {word}") > width:
                lines.append("")
            lines[-1] = f"{lines[-1]} {word}".strip()
        return lines

    def worded(self, row: list[str]) -> list[str]:
        """The row with words for its numbers: "Repair | any size | on request"."""
        return [cell and (" ".join(self.word() for _ in range(self.random.randint(1, 2)))
                          if any(map(str.isdigit, cell)) else cell) for cell in row]

    def made(self, worded: bool = False) -> Made:
        r = self.random
        count = r.randint(2, 8 if r.random() < 0.3 else 5)
        kinds = [r.choice(("word", "words", "long"))] + [
            r.choice(("number", "number", "number", "word", "words", "mixed", "long"))
            for _ in range(count - 1)]
        names = [" ".join(self.word(not i) for i in range(r.choice((1, 1, 2, 3)))) for _ in kinds]
        missing = r.choice((0, 0.1, 0.3))
        rows = [[self.cell(kind) if r.random() >= (missing if c else missing / 4) else ""
                 for c, kind in enumerate(kinds)] for _ in range(r.randint(2, 12))]
        rows = [row for row in rows if any(row)] or [[self.word(True) for _ in kinds]]
        if r.random() < 0.15:
            names = []
        if worded:
            rows[0] = self.worded([cell or self.word() for cell in rows[0]])
        table = [names, *rows] if names else rows

        style = self.style(kinds, table)
        cells, xs, ys = self.placed(table, bool(names), style)
        if r.random() < 0.1:  # drawn column after column
            cells.sort(key=lambda cell: cell[1])

        words = []
        if r.random() < 0.5:
            words += self.line(40, 60 - r.choice((14, 20, 40)), self.sentence())
        for _, _, x, top, line in cells:
            words += self.line(x, top, line)
        if r.random() < 0.5:
            words += self.line(40, ys[-1] + r.choice((4, 10, 30)), self.sentence())
        return Made(words, self.rules(style.lines, xs, ys, bool(names)), names, rows,
                    style.lines)

    def style(self, kinds: list[str], table: list[list[str]]) -> Style:
        r, count = self.random, len(kinds)
        lines = r.choice(LINES)
        padding = r.choice((2, 3, 4, 6, 10))
        most = r.choice((60, 90, 140))
        apart = [r.choice((0, 0, 20, 60)) for _ in kinds]  # wider than its text needs
        widths = [2 * padding + extra + min(most, max(_width(row[c]) for row in table))
                  for c, extra in enumerate(apart)]
        widths = [max(width, 2 * padding + max(_width(word) for row in table
                                               for word in (row[c] or "x").split()))
                  for c, width in enumerate(widths)]
        xs = [40.0]
        for width in widths:
            xs.append(xs[-1] + width)
        beside = [r.choice(("left", "center")) if c == 0 or kind in ("words", "long") and
                  r.random() < 0.7 else r.choice(("right", "right", "left", "center"))
                  for c, kind in enumerate(kinds)]
        name_beside = [r.choice((side, side, "left", "center")) for side in beside]
        if r.random() < 0.3:
            name_beside = ["left"] * count
        leading = 1.2 * SIZE
        between = r.choice((0, 2, 4, 6, 10))  # between two rows, beyond the leading
        set_at = r.choice(("top", "top", "middle", "bottom"))
        return Style(lines, padding, widths, xs, beside, name_beside, leading, between, set_at)

    def placed(self, table: list[list[str]], named: bool, style: Style):
        """([(row, column, x, top, line)], the borders of the columns, of the rows)"""
        _, padding, widths, xs, beside, name_beside, leading, between, set_at = style
        cells: list[tuple[int, int, float, float, str]] = []  # row, column, x, top, line
        ys = [60.0]
        for i, row in enumerate(table):
            texts = [self.wrapped(text, width - 2 * padding) if text else []
                     for text, width in zip(row, widths)]
            high = max(map(len, texts))
            for c, own in enumerate(texts):
                free = {"top": 0, "middle": (high - len(own)) / 2, "bottom": high - len(own)}
                for at, line in enumerate(own):
                    left, right = xs[c] + padding, xs[c + 1] - padding - _width(line)
                    side = (name_beside if named and not i else beside)[c]
                    x = {"left": left, "right": right, "center": (left + right) / 2}[side]
                    cells.append((i, c, x, ys[-1] + between / 2 + 1 + (free[set_at] + at) * leading,
                                  line))
            ys.append(ys[-1] + high * leading + between)
        return cells, xs, ys

    def parts(self) -> list[Part]:
        """A table on two to four pages, or one with its own heading on each."""
        r = self.random
        count = r.randint(2, 5)
        kinds = [r.choice(("word", "words"))] + [
            r.choice(("number", "number", "number", "word", "words", "mixed"))
            for _ in range(count - 1)]
        pages = r.randint(2, 4)
        missing = r.choice((0, 0, 0.1, 0.3))
        kind = r.choice(("goes on", "goes on", "names again", "another", "another"))
        title = " ".join(self.word(not i) for i in range(r.randint(1, 3)))
        first, year = r.choice((1, 1, 1, 3, 101, 200)), r.randint(2019, 2026)
        # What tells the headings of the tables apart, or stands on every page.
        headings = [r.choice(("", title))] * pages if kind != "another" else [
            r.choice(("{t} {y}", "{y}", "{t} {n}", "{n}", "{m:02}/{y}", "{m}/{y}", "{w}", "{t} {w}"))
        ] * pages
        if kind == "another":
            headings = [form.format(t=title, y=year + at, n=100 + first + at, m=1 + at,
                                    w=self.word(True)) for at, form in enumerate(headings)]
        top = r.choice(("", "", "{n}", "- {n} -", "{n} / {all}", "Page {n} of {all}", "club",
                        "club, page {n}"))
        bottom = r.choice(("", "", "{n}", "Page {n}", "club"))
        names, tables = [], []
        for at in range(pages):
            if not at or kind == "another" and r.random() < 0.7:
                names = [" ".join(self.word(not i) for i in range(r.choice((1, 1, 2))))
                         for _ in kinds]
            rows = [[self.cell(kind_) if not c or r.random() >= missing else ""
                     for c, kind_ in enumerate(kinds)] for _ in range(r.randint(3, 9))]
            if r.random() < 0.4:
                rows[0] = self.worded([cell or r.choice(("-", self.word())) for cell in rows[0]])
            tables.append((names, rows))
        style = self.style(kinds, [row for names, rows in tables for row in (names, *rows)])
        club = self.sentence()
        found = []
        for at, (names, rows) in enumerate(tables):
            named = not at or kind != "goes on"
            cells, xs, ys = self.placed([names, *rows] if named else rows, named, style)
            values = {"n": at + 1, "all": pages}
            words = self.line(r.choice((40, 200)), 20, top.replace("club", club).format(**values))
            if headings[at] and (not at or kind == "another"):
                words += self.line(40, 60 - r.choice((14, 20)), headings[at])
            for _, _, x, y, line in cells:
                words += self.line(x, y, line)
            words += self.line(200, max(ys[-1] + 30, 660),
                               bottom.replace("club", club).format(**values))
            found.append(Part(words, self.rules(style.lines, xs, ys, named), names, rows, named,
                              headings[at]))
        return found

    def sentence(self) -> str:
        """Of words that are not in the table."""
        return " ".join(self.word(not i) for i in range(self.random.randint(2, 9)))

    def line(self, x: float, top: float, text: str) -> list[Word]:
        words = []
        for word in text.split():
            words.append(Word(word, x, top, x + _width(word), top + SIZE))
            x += _width(word + " ")
        return words

    def rules(self, lines, xs, ys, named) -> list[Rule]:
        left, right, top, bottom = xs[0], xs[-1], ys[0], ys[-1]
        ends = [ys[0], ys[1], ys[-1]] if named else [ys[0], ys[-1]]
        across, down = {
            "all": (ys, xs), "columns": (ends, xs), "names": (ends, []),
            "first column": (ends, xs[1:2]), "rows": (ys, []),
            "box": ([top, bottom], [left, right]), "none": ([], [])}[lines]
        return ([Rule(left, y, right, y) for y in across]
                + [Rule(x, top, x, bottom) for x in down])


def wrong(made: Made, tables: list[Table]) -> set[str]:
    """What the tables found say that the made one does not."""
    place = {word: (i, c) for i, row in enumerate([made.names, *made.rows])
             for c, cell in enumerate(row) for word in cell.split() if word != "-"}
    faults, rows_of = set(), {}
    for t, table in enumerate(tables):
        if table.header:
            if any(not cell or place.get(word, (1, 0))[0] for cell in table.header
                   for word in cell.split() or [""]):
                faults.add("names that are none" if made.names else "first row as names")
        for n, row in enumerate(table.rows):
            found = [[place[word] for word in cell.split() if word in place] for cell in row]
            if len({i for cell in found for i, _ in cell}) > 1:
                faults.add("two rows as one")
            for c, cell in enumerate(found):
                if len({column for _, column in cell}) > 1:
                    faults.add("two columns as one")
                for i, column in cell:
                    rows_of.setdefault(i, set()).add((t, n))
                    if not table.header or not made.names or table.header[c] == made.names[column]:
                        continue
                    part = set(table.header[c].split()) <= set(made.names[column].split())
                    faults.add("half a name" if part else "another name")
    if any(len(at) > 1 for at in rows_of.values()):
        faults.add("split")
    return faults


def wrong_pages(parts: list[Part], pages: list[list[Table]]) -> set[str]:
    """The same of the tables on each page, their captions too."""
    faults = set()
    headings = {part.heading for part in parts} - {""}
    for part, tables in zip(parts, pages):
        faults |= wrong(Made([], [], part.names, part.rows, ""), tables)
        for table in tables:
            if table.caption in headings - {part.heading}:
                faults.add("another caption")
            if table.caption != part.heading and not any(map(str.isalpha, table.caption.replace(
                    "Page", "").replace("of", ""))) and table.caption:
                faults.add("a page number as caption")
            if set(table.caption.split()) & {word for row in part.rows for cell in row
                                             for word in cell.split() if word.isalpha()}:
                faults.add("a row as caption")
    return faults


def main(count: int, seed: int, several: bool) -> None:
    results: dict[str, Counter] = {}
    for at in range(count):
        if several:
            parts = make_pages(f"{seed}-{at}")
            pages = found_on(parts)
            kind, faults = "pages", wrong_pages(parts, pages)
            tables = sum(pages, [])
        else:
            # Every fourth has a first row of words only.
            made = make(f"{seed}-{at}", worded=at % 4 == 3)
            tables = found_in(made)
            kind, faults = made.lines, wrong(made, tables)
        counts = results.setdefault(kind, Counter())
        counts["found" if tables else "refused"] += 1
        counts["with names"] += bool(tables) and all(table.header for table in tables)
        counts.update(faults)
        if faults - ALLOWED:
            counts["wrong"] += 1
            if counts["wrong"] < 4:
                print(kind, seed, at, *sorted(faults))
    for kind, counts in sorted(results.items()):
        print(f"{kind:13}", dict(counts))
    print("all", dict(sum(results.values(), Counter())))


def make(seed, worded: bool = False) -> Made:
    return _Maker(seed).made(worded)


def make_pages(seed) -> list[Part]:
    return _Maker(seed).parts()


def found_in(made: Made) -> list[Table]:
    return [block for block in page_blocks(made.words, made.rules, 700)
            if isinstance(block, Table)]


def found_on(parts: list[Part]) -> list[list[Table]]:
    pages = [(number, page_blocks(part.words, part.rules, 700))
             for number, part in enumerate(parts, 1)]
    return [[block for block in blocks if isinstance(block, Table)]
            for _, blocks in join_pages(pages)]


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), "pages" in sys.argv)
