"""Made-up tables with known cells, set as PDF writers set them, and what a table
found in one got wrong. python -m tests.rag.random_tables <how many> <seed>"""

from __future__ import annotations

import random
import sys
from collections import Counter
from typing import NamedTuple

from backend.rag.blocks import Table
from backend.rag.layout import Rule, Word, page_blocks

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

    def made(self) -> Made:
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
        table = [names, *rows] if names else rows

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
                    side = (name_beside if names and not i else beside)[c]
                    x = {"left": left, "right": right, "center": (left + right) / 2}[side]
                    cells.append((i, c, x, ys[-1] + between / 2 + 1 + (free[set_at] + at) * leading,
                                  line))
            ys.append(ys[-1] + high * leading + between)
        if r.random() < 0.1:  # drawn column after column
            cells.sort(key=lambda cell: cell[1])

        words = []
        if r.random() < 0.5:
            words += self.line(40, 60 - r.choice((14, 20, 40)), self.sentence())
        for _, _, x, top, line in cells:
            words += self.line(x, top, line)
        if r.random() < 0.5:
            words += self.line(40, ys[-1] + r.choice((4, 10, 30)), self.sentence())
        return Made(words, self.rules(lines, xs, ys, bool(names)), names, rows, lines)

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
             for c, cell in enumerate(row) for word in cell.split()}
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


def main(count: int, seed: int) -> None:
    results: dict[str, Counter] = {}
    for at in range(count):
        made = _Maker(f"{seed}-{at}").made()
        tables = [block for block in page_blocks(made.words, made.rules, 700)
                  if isinstance(block, Table)]
        faults = wrong(made, tables)
        counts = results.setdefault(made.lines, Counter())
        counts["found" if tables else "refused"] += 1
        counts.update(faults)
        if faults - ALLOWED:
            counts["wrong"] += 1
            if counts["wrong"] < 4:
                print(made.lines, seed, at, *sorted(faults))
    for lines, counts in sorted(results.items()):
        print(f"{lines:13}", dict(counts))
    print("all", dict(sum(results.values(), Counter())))


def make(seed) -> Made:
    return _Maker(seed).made()


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
