"""Tables and columns of a PDF page: from the bytes of made-up PDFs to blocks, and
the rules alone on words placed by hand."""

import json
import random
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from backend.rag import blocks, documents, document_text, layout, limits, passages, read_pdf, store
from backend.rag.blocks import Table, Text
from backend.rag.layout import Rule, Word, page_blocks
from tests.rag import random_tables
from tests.rag.pdfs import make_page

FILES = Path(__file__).parent / "files"
NAMES = ["Plan", "Price", "Seats"]
ROWS = [["Basic", "10", ""], ["Team", "", "25"], ["Pro", "40", "100"]]
GRID = tuple((15, y, 250, y) for y in (38, 58, 78, 98, 118)) + tuple(
    (x, 38, x, 118) for x in (15, 95, 175, 250))
LEFT = ["The tenant must pay rent on", "the first day of every month.",
        "Small repairs, such as a", "broken light, are paid by", "the tenant as well."]
RIGHT = ["The landlord repairs the", "roof and the heating system.", "This is done within two",
         "weeks after the tenant has", "asked for it in writing."]


def _cells(rows, xs=(20, 100, 180), top=50, step=20):
    return [(x, top + step * r, text) for r, row in enumerate(rows)
            for x, text in zip(xs, row) if text]


def _words(cells, size=10) -> list[Word]:
    """Words of a font whose letters are half as wide as they are high; cells as in
    make_page."""
    found = []
    for x, y, text in cells:
        for part in re.finditer(r"\S+", text):
            left = x + part.start() * size / 2
            found.append(Word(part[0], left, y - size, left + len(part[0]) * size / 2, y))
    return found


def _read(data: bytes, layout_on: bool = True) -> list[list[blocks.Block]]:
    pages, plain, _ = read_pdf.read(data, 50, 450_000, layout_on)
    assert plain == (0 if layout_on else len(pages))
    return [found for _, found in pages]


def _file(name: str) -> list[list[blocks.Block]]:
    return _read((FILES / f"{name}.pdf").read_bytes())


def _characters(texts) -> Counter:
    return Counter("".join("".join(texts).split()))


# ---------- Whole PDFs ----------

@pytest.mark.parametrize("rules", [GRID, ()])
@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_a_table_keeps_its_empty_cells(rules, rotate):
    data = make_page(_cells([NAMES, *ROWS]), rules, rotate)
    assert _read(data) == [[Table(NAMES, ROWS)]]


@pytest.mark.parametrize("order", ["across", "down"])
def test_columns_are_read_one_after_the_other(order):
    cells = [(x, 50 + 12 * r, line) for x, side in ((20, LEFT), (165, RIGHT))
             for r, line in enumerate(side)]
    if order == "across":
        cells.sort(key=lambda cell: cell[1])
    [page] = _read(make_page(cells))
    assert [block.text for block in page] == ["\n".join(LEFT), "\n".join(RIGHT)]
    text = " ".join(page[0].text.split())
    assert "The tenant must pay rent on the first day of every month." in text


def test_ruled_and_wrapped():
    [[text, table]] = _file("ruled")
    assert text == Text("Our plans for the coming year.")
    assert table == Table(
        ["Plan", "Price per month", "Seats", "What is included"],
        [["Basic", "10", "", "Notes and tasks for one person"],
         ["Team", "", "25", "Everything in Basic, shared folders, a common calendar and help by "
                            "email on working days"],
         ["Pro", "40", "100", "Everything in Team and a named contact"],
         ["Custom", "", "", ""]], "Our plans for the coming year.")


def test_borderless_and_wrapped():
    [[text, table]] = _file("borderless")
    line = "All prices include tax and are valid until the end of the season."
    assert text == Text(f"Price list\n{line}")
    assert table == Table(
        ["Item", "Size", "Pack", "Price (Rs)"],
        [["Copy paper", "A4", "500", "650.00"], ["Lined notebook", "A5", "1", "120.00"],
         ["Gel pen, blue", "0.5 mm", "12", "1,440.00"],
         ["Ring binder with a clear front pocket for a title page", "A4", "1", "385.50"],
         ["Sticky notes", "76 mm", "6", "540.00"], ["Whiteboard", "90 cm", "1", "12,800.00"],
         ["Desk lamp", "", "1", "2,150.00"]], line)


def test_a_table_over_three_pages_keeps_its_names():
    pages = _file("long")
    tables = [page[-1] for page in pages]
    names = ["No.", "Room", "Checked on", "Reading"]
    assert len(pages) == 3 and pages[0][0] == Text("Meter readings")
    assert all(table.header == names and table.caption == "Meter readings" for table in tables)
    rows = [row for table in tables for row in table.rows]
    assert [row[0] for row in rows] == [f"M-{i:03d}" for i in range(1, 81)]
    assert all(len(row) == 4 and all(row) for row in rows)


def test_a_heading_then_the_left_column_then_the_right():
    [page] = _file("columns")
    assert all(isinstance(block, Text) for block in page)
    text = " ".join(" ".join(block.text for block in page).split())
    places = [text.index(part) for part in (
        "Rental agreement for the flat at 12 Garden Lane, second floor",
        "The tenant must pay rent on the first day of every month.",
        "Small repairs, such as a broken light, are paid by the tenant.",
        "without the written consent of the landlord.",
        "The landlord repairs the roof and the heating system.",
        "less the cost of any damage that is not normal wear.")]
    assert places == sorted(places)


def test_a_table_under_another_year_keeps_its_own_heading():
    first, second = _file("years")
    names = ["Region", "Units", "Income"]
    assert first == [Text("Sales 2023"), Table(
        names, [["North", "10", "900"], ["South", "20", "1500"]], "Sales 2023")]
    assert second == [Text("Sales 2024"), Table(
        names, [["North", "14", "1200"], ["South", "11", "800"]], "Sales 2024")]


def test_names_at_the_left_of_numbers_at_the_right():
    [[_, table]] = _file("names")
    assert table == Table(
        ["Item", "Quantity", "Unit price", "Total amount in rupees"],
        [["Paper", "2", "10.00", "20.00"], ["Ink", "1", "40.00", "40.00"],
         ["Gel pens", "", "12.50", "25.00"], ["Folder", "7", "35.00", "245.00"]],
        "Stock in March")


def test_a_first_row_of_words_does_not_take_the_place_of_the_names():
    [[_, table]] = _file("free")
    assert table.header == ["Service offered", "Price per hour", "Minimum time"]
    assert table.rows[0] == ["First meeting", "free", "none"]
    assert table.caption == "Our prices"


def test_a_page_that_starts_with_a_row_of_words():
    first, second, third = _file("requests")
    assert first[1].header == ["Product", "Size", "Price"]
    assert second[0].header == third[0].header == []
    assert second[0].rows[0] == ["Bench W", "any size", "on request"]
    assert third[0].rows[0] == ["Rug X", "any size", "on request"]


def test_tables_with_only_some_of_their_lines_drawn():
    [[_, invoice, _, plans]] = _file("partly")
    assert invoice == Table(["Description", "Qty", "Amount"], [
        ["Web design for the new shop including three rounds of changes and a photo day",
         "1", "900.00"],
        ["Hosting", "", "120.00"], ["Domain name", "1", "15.00"], ["Total", "", "1035.00"]],
        "Invoice for March")
    assert plans == Table(["Plan", "Price", "Users", "Help"], [
        ["Basic", "free", "one", ""], ["Team", "paid", "", "mail"], ["Pro", "", "many", "phone"]],
        "What the plans hold")


def test_prose_a_table_and_prose():
    [[before, table, after]] = _file("mixed")
    caption = "Table 1: Visitors and income by month"
    assert before.text.splitlines()[-1] == caption
    assert table == Table(["Month", "Visitors", "Income (Rs)"],
                          [["January", "1,204", "96,320"], ["February", "987", "78,960"],
                           ["March", "1,530", "122,400"], ["April", "1,611", "128,880"]], caption)
    assert after.text.startswith("April was the best month.")


def test_prose_reads_as_it_always_did():
    """A contents page, a numbered list and a signature block."""
    data = (FILES / "prose.pdf").read_bytes()
    [[page]] = _read(data)
    [[plain]] = _read(data, layout_on=False)
    assert isinstance(page, Text)
    # After the dots of a contents line pypdf sees a space or not.
    lines = [[re.sub(r"(?<=\.\.) (?=\d)", "", line).split() for line in text.splitlines()]
             for text in (page.text, plain.text)]
    assert lines[0] == [line for line in lines[1] if line]


@pytest.mark.parametrize("name", ["ruled", "borderless", "long", "columns", "mixed", "prose"])
def test_no_character_is_lost(name):
    data = (FILES / f"{name}.pdf").read_bytes()
    for number, (page, plain) in enumerate(zip(_read(data), _read(data, layout_on=False))):
        if name == "long" and number:  # its names are repeated from the first page
            page = [Table([], page[0].rows)]
        assert _characters(read_pdf._texts(page)) == _characters([plain[0].text])


def test_a_page_the_rules_break_on_is_plain_text(monkeypatch):
    data = make_page(_cells([NAMES, *ROWS]))
    real = layout.page_blocks

    def broken(*_args):
        raise RuntimeError

    for rules in (broken, lambda words, *rest: real(words[1:], *rest)):
        monkeypatch.setattr(layout, "page_blocks", rules)
        [(_, page)], plain, _ = read_pdf.read(data, 50, 450_000, True)
        assert plain == 1 and page[0].text.split() == "Plan Price Seats Basic 10 Team 25 " \
                                                      "Pro 40 100".split()


def test_after_its_time_the_rest_is_plain_text(monkeypatch):
    monkeypatch.setattr(read_pdf, "LAYOUT_SECONDS", -1)
    data = (FILES / "long.pdf").read_bytes()
    pages, plain, _ = read_pdf.read(data, 50, 450_000, True)
    assert plain == 3 and all(isinstance(block, Text) for _, page in pages for block in page)


def test_words_up_the_side_do_not_mix_with_the_table():
    side = "BT /F1 8 Tf 0 1 -1 0 290 100 Tm (Draft) Tj ET"
    data = make_page(_cells([NAMES, *ROWS]), more=side)
    assert _read(data) == [[Table(NAMES, ROWS), Text("Draft")]]


def _drawn(more: str) -> tuple[list[blocks.Block], int]:
    [(_, page)], plain, _ = read_pdf.read(make_page([], more=more), 50, 450_000, True)
    return page, plain


def test_letters_become_words_by_their_places():
    """A raised letter begins no line, a hyphen ends one, and a gap parts words even
    where the file and pdfium have no space."""
    line = "BT /F1 10 Tf 20 {} Td {} Tj ET\n"
    page, plain = _drawn(line.format(300, "(area in x) Tj 4 Ts /F1 7 Tf (2) Tj 0 Ts /F1 10 Tf (.)")
                         + line.format(280, "(a manip-)") + line.format(268, "(ulation of)")
                         + line.format(250, "(legal)") + "BT /F1 10 Tf 150 250 Td (5) Tj ET")
    assert (page, plain) == ([Text("area in x2.\na manip-\nulation of\nlegal 5")], 0)


def test_a_sign_without_a_name_leaves_the_page_to_pypdf():
    assert _drawn("BT /F1 10 Tf 20 300 Td (c\\015 2026) Tj ET")[1] == 1


def test_a_table_of_600_boxes():
    boxes = [f"{10 + 14 * c} {380 - 14 * r} 14 14 re S" for r in range(30) for c in range(20)]
    cells = [f"BT /F1 6 Tf {12 + 14 * c} {384 - 14 * r} Td ({(r * c) % 90}) Tj ET"
             for r in range(30) for c in range(20) if (r + c) % 3]
    [table], _ = _drawn("\n".join(boxes + cells))
    assert table == Table([], [[str(r * c % 90) if (r + c) % 3 else "" for c in range(20)]
                               for r in range(30)])


# ---------- The rules alone ----------

def test_a_drawing_with_many_lines_is_quick():
    place = random.Random(4).uniform
    rules = []
    for _ in range(20_000):
        x, y = place(0, 500), place(0, 700)
        rules.append(Rule(x, y, x + place(0, 90), y + place(0, 90)))
    words = [Word("word", x := place(0, 500), y := place(0, 700), x + 20, y + 10)
             for _ in range(500)]
    for count in (20_000, layout.MAX_RULES):
        started = time.perf_counter()
        found = page_blocks(words, rules[:count], 600)
        assert time.perf_counter() - started < 1
        assert _characters(read_pdf._texts(found)) == _characters(word.text for word in words)


def _table(rows, rules=(), **place) -> list[blocks.Block]:
    return page_blocks(_words(_cells(rows, **place)), [Rule(*rule) for rule in rules], 300)


def test_a_merged_cell_puts_its_text_in_its_first():
    rules = [rule for rule in GRID if rule != (95, 38, 95, 118)] + [(95, 38, 95, 98)]
    rows = [*ROWS[:2], ["All plans end in June", "", "9"]]
    assert _table([NAMES, *rows], rules) == [Table(NAMES, rows)]


def test_rows_without_lines_between_them_are_still_rows():
    """Only the columns and the names are ruled, as on many invoices."""
    rules = [rule for rule in GRID if rule[1] in (38, 58) or rule[3] == 118]
    rows = [["Pen", "2", "10"], ["Ink", "1", "40"], ["Pad", "7", "35"]]
    assert _table([NAMES, *rows], rules) == [Table(NAMES, rows)]


def test_boxes_around_paragraphs_are_not_a_table():
    long = " ".join(["word"] * 9)
    cells = [(20 + 260 * c, 50 + 100 * r + 12 * n, long)
             for r in range(2) for c in range(2) for n in range(5)]
    rules = [Rule(10, y, 530, y) for y in (30, 130, 230)] + [
        Rule(x, 30, x, 230) for x in (10, 270, 530)]
    found = page_blocks(_words(cells), rules, 540)
    assert not any(isinstance(block, Table) for block in found)


def test_cells_centred_beside_a_longer_one_are_one_row():
    lines = [(20, 50, "Clause"), (100, 50, "Who"), (180, 50, "What"),
             (180, 80, "Pays on the first day"), (20, 86, "Rent"), (100, 86, "Tenant"),
             (180, 92, "of every month"), (20, 122, "Roof"), (180, 122, "Is repaired"),
             (20, 152, "Garden"), (100, 152, "All"), (180, 152, "Is open")]
    assert page_blocks(_words(lines), [], 300) == [Table(["Clause", "Who", "What"], [
        ["Rent", "Tenant", "Pays on the first day of every month"],
        ["Roof", "", "Is repaired"], ["Garden", "All", "Is open"]])]


def test_two_rows_set_close_are_not_joined():
    """Pairs of rows with a gap between the pairs: each value stays in its own row."""
    rows = [["Basic", "10", ""], ["Team", "", "25"], ["Pro", "40", ""], ["Max", "", "90"]]
    cells = [(20, 50, "Plan"), (100, 50, "Price"), (180, 50, "Seats")]
    for y, row in zip((80, 92, 122, 134), rows):
        cells += [(x, y, text) for x, text in zip((20, 100, 180), row) if text]
    found = page_blocks(_words(cells), [], 300)
    lines = "\n".join(block.text for block in blocks.flat(found)).splitlines()
    assert lines == ["Plan Price Seats", "Basic 10", "Team 25", "Pro 40", "Max 90"]


def test_names_on_two_lines_are_one_row():
    cells = [(100, 50, "Sales in"), (180, 50, "Sales in"), (20, 61, "Region"),
             (100, 61, "May 2025"), (180, 61, "May 2026")]
    cells += _cells([["North", "1", "2"], ["South", "3", ""], ["East", "5", "6"]], top=85)
    [table] = page_blocks(_words(cells), [], 300)
    assert table.header == ["Region", "Sales in May 2025", "Sales in May 2026"]


@pytest.mark.parametrize("first,names", [
    (["Plan", "Price", "Seats"], True), (["", "Price", "Seats"], True),
    (["Free", "0", "1"], False), (["Plan", "", "Seats"], False),
    (["Name:", "Ada", "Lee"], False), (["Q1", "Q2", "Q3"], True)])
def test_what_names_columns(first, names):
    found = [block for block in _table([first, *ROWS], GRID) if isinstance(block, Table)]
    assert found == [Table(first, ROWS) if names else Table([], [first, *ROWS])]


@pytest.mark.parametrize("text,number", [
    ("1,250.00", True), ("-5%", True), ("(300)", True), ("$5", True), ("Rs 450", True),
    ("NPR 20", True), ("€ 2.40", True), ("१,२००", True), ("2026-03-12", True), ("10 GB", True),
    ("Q1", False), ("Room 5", False), ("Price", False), ("-", False), ("", False),
    ("May 2025", False)])
def test_what_is_a_number(text, number):
    assert layout.is_number(text) is number


@pytest.mark.parametrize("lines", [
    # Two numbered lists, labels with values, two signatures, code with remarks.
    [["1.", "2019"], ["2.", "2020"], ["3.", "2021"]],
    [["1.", "Pack all of the books"], ["2.", "Label the boxes"], ["3.", "Call the movers"]],
    [["Name:", "Maya"], ["Town:", "Dharan"], ["Work:", "Teacher"], ["Born:", "1990"]],
    [["________", "________"], ["Landlord", "Tenant"], ["Date:", "Date:"]],
    [["def area(w):", "both in metres here"], ["return w", "one side only it is"],
     ["for x in y:", "a list of the rooms"], ["print(x)", "one on each line so"]]])
def test_what_is_not_a_table_or_columns_stays_as_lines(lines):
    [page] = _table(lines, xs=(20, 130), step=13)
    assert page == Text("\n".join(" ".join(line) for line in lines))


def test_columns_too_close_together_are_not_told_apart():
    lines = [["Pens", "10"], ["Inks", "40"], ["Pads", "35"]]
    words = _words(_cells(lines, xs=(20, 42)), size=8)  # 6 points apart
    assert page_blocks(words, [], 300) == [Text("Pens 10\nInks 40\nPads 35")]


def test_code_with_remarks_beside_it_is_not_two_columns():
    code = [["def area of one room", "both in metres"], ["ab c d", "square metres or so"],
            ["for x in y z", "all of the rooms on it"], ["print x now", "a line"],
            ["if x is no y", "no room"]]
    assert _table(code, xs=(20, 150), step=13) == [Text("\n".join(" ".join(row) for row in code))]


def test_cells_that_do_not_line_up_are_not_a_table():
    words = _words([(x + 11 * (r * k % 4), 50 + 14 * r, text) for r in range(4)
                    for k, (x, text) in enumerate(((20, "one"), (100, "two"), (200, "six")), 1)])
    assert page_blocks(words, [], 300) == [Text("\n".join(["one two six"] * 4))]


def test_prose_beside_a_short_table_is_not_its_cell():
    rows = [["Pen", "blue", "The tenant must pay the rent"],
            ["Ink", "red", "on the first day of a month"],
            ["Pad", "white", "and tells the landlord of any"],
            ["Box", "grey", "damage as soon as it is seen"]]
    assert _table(rows, xs=(20, 70, 130), step=13) == [Text("\n".join(map(" ".join, rows)))]


def test_lists_side_by_side_are_read_as_drawn():
    lists = [["Pen", "Ink", "Pad"], ["Nepal", "Peru", "Kenya"], ["Asha", "Bimal", "Dipa"]]
    cells = [(20 + 80 * c, 50 + 14 * r, text) for c, names in enumerate(lists)
             for r, text in enumerate(names)]
    assert page_blocks(_words(cells), [], 300) == [
        Text("\n".join(text for names in lists for text in names))]


def test_a_close_line_that_is_a_row_of_its_own():
    """Its number stands under another number; or a line drawn above it says that it
    belongs to the row below."""
    cells = _cells([NAMES, *ROWS], step=24)
    below = [(180, 86, "31")]
    [table] = page_blocks(_words(cells + [(180, 74, "7"), *below]), [], 300)
    assert table.rows[:2] == [["Basic", "10", "7"], ["", "", "31"]]
    cells = [cell for cell in cells if cell[2] != "10"] + [(100, 86, "cheap")]
    [joined] = page_blocks(_words(cells), [], 300)
    [ruled] = page_blocks(_words(cells), [Rule(15, 79, 250, 79)], 300)
    assert joined.rows[0] == ["Basic", "cheap", ""]
    assert ruled.rows[:2] == [["Basic", "", ""], ["Team", "cheap", "25"]]


def test_what_stands_apart_above_and_below_is_not_in_the_table():
    cells = [(20, 20, "lib(1)"), (100, 20, "Manual"), (180, 20, "lib(1)")]
    cells += _cells([NAMES, *ROWS], step=13) + [(20, 107, "See note")]
    assert page_blocks(_words(cells), [], 300) == [
        Text("lib(1) Manual lib(1)"), Table(NAMES, ROWS), Text("See note")]


def test_the_last_row_may_have_only_its_name():
    rows = [*ROWS, ["Max", "", ""]]
    assert _table([NAMES, *rows]) == [Table(NAMES, rows)]


def test_a_date_above_the_right_column_comes_first():
    cells = [(x, 80 + 12 * r, line) for x, side in ((20, LEFT), (185, RIGHT))
             for r, line in enumerate(side)]
    found = page_blocks(_words([*cells, (260, 50, "3 March")]), [], 330)
    assert [block.text for block in found] == ["3 March", "\n".join(LEFT), "\n".join(RIGHT)]


def test_a_ruled_table_inside_a_box_of_a_form():
    frame = [(5, y, 290, y) for y in (10, 25, 130)] + [(x, 10, x, 130) for x in (5, 270, 290)]
    words = _words([(20, 22, "Form"), (272, 22, "B"), (272, 125, "C"), *_cells([NAMES, *ROWS])])
    found = page_blocks(words, [Rule(*rule) for rule in [*frame, *GRID]], 300)
    assert found == [Text("Form B"), Table(NAMES, ROWS, "Form B"), Text("C")]


def test_a_large_heading_is_not_columns():
    """Its spaces are wider than the least gutter."""
    lines = ["The new house", "for old books", "and any child"]
    words = _words([(20, 60 + 50 * n, line) for n, line in enumerate(lines)], size=40)
    assert page_blocks(words, [], 600) == [Text("\n".join(lines))]


def test_another_table_below_does_not_take_the_names():
    other = [["City", "People", "Schools"], ["Ilam", "900", "2"], ["Jumla", "", "1"],
             ["Dharan", "400", "8"]]
    words = _words(_cells([NAMES, *ROWS], step=13) + _cells(other, top=117, step=13))
    assert page_blocks(words, [], 300) == [Table(NAMES, ROWS), Table(other[0], other[1:])]


def test_a_table_cut_by_an_odd_line_does_not_name_columns_after_a_row():
    rows = [["Nepal", "Kathmandu", "Nepali"], ["Peru", "Lima", "Spanish"]]
    more = [["Kenya", "Nairobi", "Swahili"], ["Norway", "Oslo", "Norwegian"],
            ["Japan", "Tokyo", "Japanese"]]
    names = ["Country", "Capital", "Language"]
    cells = _cells([names, *rows], step=14) + _cells(more, top=106, step=14) + [
        (20, 92, "Countries that joined in the year after that one")]
    first, _, second = page_blocks(_words(cells), [], 300)
    assert first.header == names and second == Table([], more, second.caption)


def test_a_table_inside_a_page_column():
    table = [["Year", "Loans"], ["2024", "310"], ["2025", ""], ["2026", "402"]]
    left = [(20, 50 + 12 * n, line) for n, line in enumerate(LEFT)]
    left += _cells(table, xs=(20, 100), top=125, step=14)
    left += [(20, 190 + 12 * n, line) for n, line in enumerate(LEFT)]
    right = [(200, 50 + 12 * n, line) for n, line in enumerate(RIGHT * 3)]
    found = page_blocks(_words(left + right), [], 360)
    assert found[1] == Table(table[0], table[1:])
    assert [block.text for block in (found[0], found[2], found[3])] == [
        "\n".join(LEFT), "\n".join(LEFT), "\n".join(RIGHT * 3)]


# ---------- From page to page ----------

def _pages(*rows, edges=((20, 45), (100, 120), (180, 200))):
    return [(number, [Table(header, body, caption, edges)])
            for number, (header, body, caption) in enumerate(rows, 1)]


def test_a_continued_table_takes_names_and_caption():
    pages = _pages((NAMES, ROWS, "Plans"), ([], ROWS, ""), (NAMES, ROWS, "x"))
    assert layout.join_pages(pages) == [(n, [Table(NAMES, ROWS, "Plans")]) for n in (1, 2, 3)]


def test_words_that_may_be_names_or_a_row_are_a_row_without_names():
    """The next page may go on, or have another table: neither names are sure."""
    rows = [["Peru", "Lima", "Spanish"], ["Japan", "Tokyo", "Japanese"]]
    names = ["Country", "Capital", "Language"]
    joined = layout.join_pages(_pages((names, rows, "Countries"), (rows[0], rows[1:], "")))
    assert joined[1] == (2, [Table([], rows)])


@pytest.mark.parametrize("first_row", [
    ["City", "People", "Schools"], ["Mirror N", "any size", "on request"]])
@pytest.mark.parametrize("found_as_names", [True, False])
@pytest.mark.parametrize("line_below", [[], [Text("Pots 8")]])
def test_a_row_of_words_at_the_top_of_a_page_names_nothing(first_row, found_as_names, line_below):
    """Not its own page, nor a later one: it may be a row of the table before."""
    more = [["Ilam", "900", "2"], ["Jumla", "80", "1"]]
    second = Table(first_row, more) if found_as_names else Table([], [first_row, *more])
    edges = _pages((NAMES, ROWS, ""))[0][1][0].edges
    pages = [(1, [Table(NAMES, ROWS, "Plans", edges), *line_below]),
             (2, [Text("2"), replace(second, caption="2", edges=edges)]),
             (3, [Text("3"), Table([], ROWS, "3", edges)])]
    assert layout.join_pages(pages)[1:] == [
        (2, [Text("2"), Table([], [first_row, *more])]), (3, [Text("3"), Table([], ROWS)])]


@pytest.mark.parametrize("second", [
    _pages(([], ROWS, ""), edges=((20, 45), (130, 150), (220, 240)))[0][1],
    _pages(([], [row[:2] for row in ROWS], ""), edges=((20, 45), (100, 120)))[0][1],
    [Text("Another list"), *_pages(([], ROWS, ""))[0][1]]])
def test_another_table_on_the_next_page_keeps_its_own(second):
    pages = [*_pages((NAMES, ROWS, "Plans")), (2, second)]
    assert layout.join_pages(pages) == pages


def test_page_headers_and_numbers_do_not_part_a_table():
    def page(number, header):
        return number, [Text("Club of readers"), *_pages((header, ROWS, ""))[0][1],
                        Text(f"Page {number} of 2")]
    joined = layout.join_pages([page(1, NAMES), page(2, [])])
    assert joined[1][1][1] == Table(NAMES, ROWS)


@pytest.mark.parametrize("before,after,goes_on", [
    ("Club of readers", "Club of readers", True), ("1", "2", True), ("- 1 -", "- 2 -", True),
    ("Page 1 of 9", "Page 2 of 9", True), ("Club, page 1", "Club, page 2", True),
    ("1 / 9", "2 / 9", True), ("1/2024", "2/2024", False), ("01/2024", "02/2024", False),
    ("01/24", "02/24", False), ("1 of 3", "2 of 4", False), ("101", "102", False),
    ("Page 1 of 2023", "Page 2 of 2024", False), ("Page 1", "Page 7", False), ("Beds, page 1", "Desks, page 2", False),
    ("Sales 2023", "Sales 2024", False), ("Room 101", "Room 102", False), ("2023", "2024", False),
    ("Part 1", "Part 2", False), ("Sales 2023, page 1", "Sales 2024, page 2", False)])
@pytest.mark.parametrize("place", ["above", "below"])
def test_what_is_only_a_header_or_footer(before, after, goes_on, place):
    """Another number is another heading: its table must not take the caption above."""
    def page(number, text, header, caption):
        [(_, [table])] = _pages((header, ROWS, caption))
        return number, [Text(text), table] if place == "above" else [table, Text(text)]
    _, second = layout.join_pages([page(1, before, NAMES, "Plans"), page(2, after, [], "")])
    [table] = [block for block in second[1] if isinstance(block, Table)]
    assert table == (Table(NAMES, ROWS, "Plans") if goes_on else Table([], ROWS))


# ---------- Never a value under another name ----------

def test_made_up_tables_have_no_value_in_a_wrong_place():
    """Refused is fine. With other seeds about 1 in 500 of those found has a fault
    (python -m tests.rag.random_tables 6000 1)."""
    found = 0
    # The last ones are a check each: without it, their tables have a fault.
    for seed in (*range(600), 1396, 2170, 2776, 3589, 4684):
        made = random_tables.make(f"test-{seed}")
        tables = random_tables.found_in(made)
        found += bool(tables)
        faults = random_tables.wrong(made, tables) - random_tables.ALLOWED
        assert not faults, (seed, faults)
    assert found > 300


def test_made_up_tables_whose_first_row_is_words():
    """58 is a known fault: long cells there are read as columns of the page."""
    made = [random_tables.make(f"test-{seed}", worded=True) for seed in range(300)]
    tables = list(map(random_tables.found_in, made))
    faults = {seed for seed in range(300)
              if random_tables.wrong(made[seed], tables[seed]) - random_tables.ALLOWED}
    assert faults <= {58} and sum(map(bool, tables)) > 160


def test_made_up_tables_on_several_pages():
    """Names, captions and rows. 326 is a known fault: the first page's table is not
    found, so nothing says that the second page goes on with it."""
    parts = [random_tables.make_pages(f"test-{seed}") for seed in range(400)]
    pages = list(map(random_tables.found_on, parts))
    faults = {seed for seed in range(400)
              if random_tables.wrong_pages(parts[seed], pages[seed]) - random_tables.ALLOWED}
    named = sum(any(table.header for page in found for table in page) for found in pages)
    assert faults <= {326} and named > 200


def _seen(words, rules=()) -> list[tuple[list[str], list[list[str]]]]:
    return [(block.header, block.rows) for block in page_blocks(words, list(rules), 500)
            if isinstance(block, Table)]


def test_lines_that_start_with_a_number_are_not_sentences_that_go_on():
    streets = [f"{n} Garden Lane near the old market" for n in (12, 7, 40, 3)]
    assert not layout._is_running(streets, [0.9] * 4)


def test_a_row_of_names_for_fewer_columns_names_none():
    rows = [["Pen", "2", "10"], ["Ink", "1", "40"], ["Pad", "7", "35"]]
    words = _words(_cells([["Item", "", "Price"], *rows]))
    assert _seen(words) == [([], rows)]


FEES = [["Advice", "free", "none"], ["Visa", "80", "5"], ["Permit", "120", "30"],
        ["Card", "15", "2"]]


def _fees(above, step=16) -> list:
    """Fees at the right of their columns, under these cells."""
    right = [(x - 5 * len(text), 70 + step * r, text) for r, row in enumerate(FEES)
             for x, text in zip((50, 317, 437), row)]
    left = [(20, 70 + step * r, row[0]) for r, row in enumerate(FEES)]
    return _words(above + [cell for cell in right if cell[0] > 60] + left)


@pytest.mark.parametrize("above,header", [
    ([(20, 54, "Service"), (203, 54, "Fee"), (323, 54, "Days")], ["Service", "Fee", "Days"]),
    ([(20, 54, "Service"), (323, 54, "Days")], []),  # which one has no name?
    ([(20, 42, "Service"), (203, 42, "Fee"), (323, 42, "Days"), (323, 54, "needed")], []),
    ([(20, 42, "Service"), (203, 42, "Fee"), (323, 42, "Days"), (20, 54, "offered")], [])])
def test_words_above_numbers_are_not_names_under_a_row_that_may_be(above, header):
    assert _seen(_fees(above)) == [(header, FEES)]


@pytest.mark.parametrize("above", [
    [(20, 54, "Fees")], [(20, 54, "which is what each of them costs now")],
    [(20, 54, "-fee"), (90, 54, "The kinds of fee that we know.")]])
def test_a_title_or_a_sentence_above_does_not_hide_the_names(above):
    rows = [["Service", "Fee", "Days"], *FEES[1:]]
    assert _seen(_words(above) + _words(_cells(rows, top=70, step=16))) == [(rows[0], rows[1:])]


@pytest.mark.parametrize("above,named", [
    (["Item", "Size", "Price"], False), (["To: Al", "From: Bo", "Day: Monday"], True)])
def test_names_above_the_drawn_lines_are_not_the_first_row(above, named):
    rows = [["Repair", "any size", "on request"], ["Lamps", "1", "60"], ["Rugs", "3", "80"]]
    words = _words(_cells([above, *rows]))
    assert _seen(words, _box((15, 95, 175, 250), (62, 82, 102, 122))) == [
        (rows[0], rows[1:]) if named else ([], rows)]


def test_a_dash_is_not_a_name():
    first = ["Repair", "-", "free"]
    [_, second] = layout.join_pages(_pages((NAMES, ROWS, "Plans"), (first, ROWS, "")))
    assert second == (2, [Table(NAMES, [first, *ROWS], "Plans")])


@pytest.mark.parametrize("first", [
    ["Region", "2023", "2024"], ["Region", "2024", "Change"], ["Pupil", "1st", "2nd"],
    ["", "Price", "Seats"], ["Room", "", "Rent"], ["Meter:", "Low", "High"]])
@pytest.mark.parametrize("named", [True, False])
def test_what_may_be_names_of_another_table_takes_none(first, named):
    page = (first, ROWS, "") if named else ([], [first, *ROWS], "")
    [_, second] = layout.join_pages(_pages((["Item", "Qty", "Total"], ROWS, "Stock"), page))
    assert second == (2, [Table([], [first, *ROWS])])


@pytest.mark.parametrize("first", [["Team", "", "25"], ["North", "2023", "1,200"]])
def test_a_row_with_a_number_goes_on(first):
    [_, second] = layout.join_pages(_pages((NAMES, ROWS, "Plans"), ([], [first, *ROWS], "")))
    assert second == (2, [Table(NAMES, [first, *ROWS], "Plans")])


@pytest.mark.parametrize("between", [[], ["All prices in rupees"]])
@pytest.mark.parametrize("gap", [16, 30, 38])
def test_a_row_of_words_is_no_names_with_the_names_further_above(gap, between):
    """`gap`: from the names down to the next line; the rows are 16 apart."""
    rows = [["First visit", "free", "none"], ["Garden plan", "45.00", "2"],
            ["Planting", "30.00", "4"], ["Watering", "20.00", "1"]]
    top = 50 + gap + gap * len(between)
    cells = [*_cells([["Service", "Price", "Hours"]]), *_cells(rows, top=top, step=16),
             *((20, 50 + gap, text) for text in between)]
    tables = [block for block in page_blocks(_words(cells), [], 300) if isinstance(block, Table)]
    assert all(table.header in ([], ["Service", "Price", "Hours"]) for table in tables)


def test_a_blank_row_under_the_names_does_not_make_the_next_row_names():
    tables = [block for block in _file("blank")[0] if isinstance(block, Table)]
    assert tables and all("First visit" not in table.header for table in tables)


def test_names_again_on_the_next_page_stay_after_a_line_between():
    """The page before did not end with its table, so the caption is not carried."""
    edges = _pages((NAMES, ROWS, ""))[0][1][0].edges
    table = Table(NAMES, ROWS, "", edges)
    pages = [(1, [table, Text("See the next page")]), (2, [table])]
    assert layout.join_pages(pages)[1] == (2, [table])


def test_a_drawn_row_with_one_filled_cell_is_not_a_title():
    rows = [["Sun", ""], ["Moon", "bright"], ["Star", "far"]]
    assert _seen(_words(_cells(rows, xs=(20, 100))), _box((15, 95, 175), (42, 62, 82, 102))) == [
        ([], rows)]


def test_a_row_above_a_table_is_not_its_caption():
    """The middle of a table that is found only in part."""
    rows = [["Vera", "7", "10"], ["Bob", "4", "20"], ["Cy", "9", "30"]]
    cells = _cells([["Ada", "", ""]]) + _cells(rows, top=70)
    assert all(block.caption == "" for block in page_blocks(_words(cells), [], 500)
               if isinstance(block, Table))


def test_two_numbers_are_never_one_cell():
    """A gap too small for two columns, too wide for one number."""
    cells = [(x, 50 + 16 * r, text) for r, row in enumerate(
        [["Item", "Qty Price"], ["Pen", "2"], ["Ink", "1"], ["Pad", "7"]])
        for x, text in zip((20, 100), row)]
    cells += [(112, 66 + 16 * r, text) for r, text in enumerate(("10", "40", "35"))]
    assert _seen(_words(cells)) == []


@pytest.mark.parametrize("text", [
    "Blue folder with a clear front pocket", "Blueprintfolderwithpocket"])
def test_text_over_a_border_is_not_cut_in_two(text):
    """It may belong to either cell, so the page is read as lines."""
    cells = [(20, 50, "Item"), (100, 50, "Note"), (180, 50, "Price"), (20, 70, text),
             (230, 70, "385"), (20, 90, "Ink"), (100, 90, "black"), (180, 90, "40")]
    assert page_blocks(_words(cells), [Rule(*r) for r in GRID], 300) == [
        Text(f"Item Note Price\n{text} 385\nInk black 40")]


def test_an_underlined_line_does_not_part_its_cell():
    cells = [(17, 50, "Task"), (100, 50, "Days"), (17, 70, "Read all"), (17, 82, "of it"),
             (100, 76, "4"), (17, 102, "Pay"), (100, 102, "1")]
    rules = [Rule(15, y, 175, y) for y in (38, 56, 88, 108)] + [
        Rule(x, 38, x, 108) for x in (15, 95, 175)] + [Rule(17, 72, 57, 72)]
    assert _seen(_words(cells), rules) == [
        (["Task", "Days"], [["Read all of it", "4"], ["Pay", "1"]])]


def test_rows_of_a_group_set_close_are_not_joined():
    rows = [["Monday", "Maths", "Red"], ["", "Physics", "Blue"], ["Tuesday", "Art", "Green"],
            ["", "Music", "Red"], ["Friday", "Sport", "Gym"]]
    cells = [(20, 50, "Day"), (100, 50, "Subject"), (180, 50, "Room")]
    for y, row in zip((74, 86, 110, 122, 146), rows):
        cells += [(x, y, text) for x, text in zip((20, 100, 180), row) if text]
    assert _seen(_words(cells)) == [(["Day", "Subject", "Room"], rows)]


@pytest.mark.parametrize("rows,names", [
    ([["Tenant", "Ada Lovelace"], ["Address", "12 Garden Lane"], ["Rent", "900 a month"]], False),
    ([["Item", "Price"], ["Pen", "10"], ["Ink", "40"]], True)])
def test_two_columns_have_names_only_above_numbers(rows, names):
    rules = [Rule(15, y, 250, y) for y in (38, 58, 78, 98)] + [
        Rule(x, 38, x, 98) for x in (15, 95, 250)]
    assert _seen(_words(_cells(rows, xs=(20, 100))), rules) == [
        (rows[0], rows[1:]) if names else ([], rows)]


def _box(xs, ys) -> list[Rule]:
    return [Rule(xs[0], y, xs[-1], y) for y in ys] + [Rule(x, ys[0], x, ys[-1]) for x in xs]


def test_a_drawn_column_that_holds_several_is_not_one():
    """Lines between all rows, but only after the first column."""
    rows = [["Small", "1", "2", "3"], ["Medium", "4", "", "6"], ["Large", "7", "8", "9"]]
    words = _words(_cells([["Model", "A", "B", "C"], *rows], xs=(20, 100, 130, 160)))
    assert _seen(words, _box((15, 95, 200), (38, 58, 78, 98, 118))) == [
        (["Model", "A", "B", "C"], rows)]


def test_a_drawn_row_that_holds_several_is_not_one():
    rows = [["Pen", "10"], ["Ink", "40"], ["Pad", "35"], ["Cup", "5"]]
    cells = [(x, y, text) for y, row in zip((50, 70, 82, 102, 122), [["Item", "Price"], *rows])
             for x, text in zip((20, 100), row)]
    assert _seen(_words(cells), _box((15, 95, 180), (38, 58, 90, 110, 130))) == [
        (["Item", "Price"], rows)]


def test_numbers_side_by_side_on_a_page_without_words_are_not_joined():
    rows = [["11", "20", "31"], ["12", "21", "32"], ["13", "22", "33"], ["14", "23", "34"]]
    assert _seen(_words(_cells(rows, xs=(20, 37, 100), step=16))) == []


def test_names_that_do_not_stand_over_the_columns_name_none():
    rows = [["Pen", "2", "10"], ["Ink", "1", "40"], ["Pad", "", "35"], ["Cup", "7", "5"]]
    words = _words(_cells([["North", "South", "East"]], xs=(20, 62, 104))
                   + _cells(rows, xs=(20, 200, 320), top=66))
    assert _seen(words) == [([], rows)]


def test_two_close_rows_at_the_top_are_not_names_on_two_lines():
    rows = [["Monday", "Maths", "Red"], ["", "Physics", "Blue"], ["Tuesday", "Art", "Green"],
            ["Friday", "Sport", "Gym"]]
    cells = [(x, y, text) for y, row in zip((50, 62, 86, 110), rows)
             for x, text in zip((20, 100, 180), row) if text]
    assert _seen(_words(cells)) == [(rows[0], rows[1:])]


def test_words_right_under_a_table_are_not_names():
    """They may be a row of it that has other columns."""
    rows = [["Vera", "Cook", "North"], ["Bob", "Nurse", "South"], ["Cy", "Clerk", "East"],
            ["Ada", "Baker", "West"]]
    words = _words(_cells([["Item", "Price"], ["Pen", "10"], ["Ink", "40"]])
                   + _cells(rows, xs=(20, 130, 240), top=106))
    assert _seen(words, _box((15, 95, 180), (38, 56, 76, 96)))[1] == ([], rows)


def test_a_part_of_a_table_does_not_name_its_columns_after_a_row():
    """Its first rows are lines of text here: a long cell runs into the next column."""
    rows = [["Vera", "Cook", "North"], ["Bob", "Nurse", "South"], ["Cy", "Clerk", "East"]]
    cells = _cells([["Name", "Work", "Place"], ["Ada", "Nurse and the head of the ward", "West"]],
                   xs=(20, 100, 255)) + _cells(rows, top=90)
    assert _seen(_words(cells)) == [([], rows)]


# ---------- What the service accepts ----------

def test_tables_past_the_limits_of_the_service_are_plain_text(monkeypatch):
    monkeypatch.setattr(limits, "BLOCKS_PER_PAGE", 3)
    page = [Text("Plans"), Table(NAMES, ROWS)]
    pages = [(n, list(page)) for n in range(1, 5)]
    flat = [Text("Plans\n\nPlan Price Seats\nBasic 10\nTeam 25\nPro 40 100")]
    # 3 x 4 cells each: room for two tables.
    found = read_pdf._within_limits(pages, 4, 24 * limits.CELL_CHARS)
    assert [blocks_ for _, blocks_ in found] == [page, page, flat, flat]
    # Six blocks, one for each page still to come.
    found = read_pdf._within_limits(pages, 2, 10_000)
    assert [blocks_ for _, blocks_ in found] == [page, page, flat, flat]
    monkeypatch.setattr(limits, "SPARE_BYTES", 10)
    many = [(1, [Table([], [["1", ""]] * 100)])]
    [(_, [only])] = read_pdf._within_limits(many, 2, 10_000)
    assert only == Text("\n".join(["1"] * 100))


def test_table_text_counts_towards_the_longest_document():
    data = make_page(_cells([NAMES, *ROWS]))
    with pytest.raises(read_pdf.Refused, match="long"):
        read_pdf.read(data, 50, 40, True)


def test_a_table_too_long_with_its_names_is_stored_as_lines(monkeypatch):
    rows = [[f"M-{n:03d}", "x" * 40] for n in range(300)]
    page = [Text("Readings"), Table(["Where the meter is " * 10, "Reading"], rows)]
    monkeypatch.setattr(document_text, "_pdf_pages", lambda _data: [(1, page)])
    least = len(passages.split([(1, blocks.flat(page))]))
    assert len(passages.split([(1, page)])) > least
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS", str(least))
    kind, pages, chunks, _ = documents._read_file("a.pdf", b"%PDF-1.7")
    assert (kind, pages, len(chunks)) == ("pdf", 1, least)
    text = "\n".join(chunk for _, chunk in chunks)
    assert "|" not in text and all(" ".join(row) in text for row in rows)
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS", str(least - 1))
    with pytest.raises(store.InvalidInput, match="too long"):
        documents._read_file("a.pdf", b"%PDF-1.7")


def test_the_place_of_columns_stays_out_of_the_answer():
    pages = _pages((NAMES, ROWS, ""))
    assert "edges" not in blocks.to_json(pages)
    assert blocks.from_value(json.loads(blocks.to_json(pages))) == pages
