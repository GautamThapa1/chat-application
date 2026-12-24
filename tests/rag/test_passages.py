"""Blocks to passages: a table keeps every value with its column and row names."""

import re
import time
import tracemalloc

import pytest

from backend.llm.chunking import split_text
from backend.rag import passages
from backend.rag.blocks import Table, Text
from backend.rag.passages import markdown_blocks, split, table_passages

T = Table(["Plan", "Price", "Seats"], [["Basic", "10", ""], ["Team", "", "25"]], "Plans in 2026")


def test_a_table_keeps_empty_cells_and_its_caption():
    assert table_passages(T, 1500) == [
        "Plans in 2026\n\n| Plan | Price | Seats |\n| --- | --- | --- |\n"
        "| Basic | 10 |  |\n| Team |  | 25 |"]


def test_a_table_with_no_header_has_empty_names():
    assert table_passages(Table([], [["a", "b"]]), 1500) == ["|  |  |\n| --- | --- |\n| a | b |"]


def test_a_long_table_splits_between_rows_and_repeats_its_names():
    rows = [[f"Item {i}", str(i * 3)] for i in range(300)]
    found = table_passages(Table(["Item", "Price"], rows, "Stock"), 1500)
    assert len(found) > 1 and all(len(p) <= 1500 for p in found)
    assert all(p.startswith("Stock\n\n| Item | Price |\n| --- | --- |\n") for p in found)
    body = [line for p in found for line in p.splitlines()[4:]]
    assert body == [f"| {a} | {b} |" for a, b in rows]  # each row once, in order


def test_a_wide_table_splits_between_cells_and_repeats_the_first():
    names = ["Name"] + [f"Measurement {i:02d}" for i in range(30)]
    rows = [["Ward A"] + [f"value number {i:02d} " + "x" * 60 for i in range(30)]]
    found = table_passages(Table(names, rows), 1500)
    assert all(len(p) <= 1500 for p in found)
    for i in range(30):
        [home] = [p for p in found if f"value number {i:02d}" in p]
        assert f"Measurement {i:02d}" in home and "Ward A" in home


def test_one_huge_cell_is_split_and_nothing_is_lost():
    words = [f"w{i}" for i in range(900)]
    found = table_passages(Table(["Clause", "Text"], [["7", " ".join(words)]]), 1500)
    assert all(len(p) <= 1500 and "| Clause | Text |" in p for p in found)
    assert [w for p in found for w in re.findall(r"w\d+", p)] == words


def test_a_cell_cannot_break_out_of_its_row():
    [p] = table_passages(Table(["a"], [["x | y\nz \\"]]), 1500)
    assert p.splitlines()[-1] == r"| x \| y z \\ |"


def test_a_split_cell_never_cuts_an_escape_in_two():
    cell = "|\\" * 2000
    found = table_passages(Table(["a", "b"], [["k", cell]]), 1500)
    assert all(len(p) <= 1500 for p in found)
    blocks = [markdown_blocks(p) for p in found]
    assert "".join(b[0].rows[0][1] for b in blocks) == cell


def test_long_names_and_first_cells_are_cut_only_in_repeats():
    name, key = "n" * 300, "k" * 300
    values = [str(i) * 900 for i in range(1, 4)]
    found = table_passages(Table([name, "a", "b", "c"], [[key, *values]]), 1500)
    assert all(len(p) <= 1500 for p in found)
    assert name in found[0] and key in found[0]
    assert all("n" * 199 + "…" in p and "k" * 199 + "…" in p for p in found[1:])
    assert all(any(v in p for p in found) for v in values)


def test_a_name_too_long_for_a_passage_is_still_written_once():
    words = [f"n{i}" for i in range(600)]
    found = table_passages(Table([" ".join(words), "a"], [["k", "v"]]), 1500)
    assert all(len(p) <= 1500 for p in found)
    seen = [w for p in found for w in re.findall(r"n\d+\b", p)]
    assert set(words) <= set(seen)


def test_a_table_of_names_alone_is_kept():
    assert table_passages(Table(["a", "b"], []), 1500) == ["| a | b |\n| --- | --- |"]
    names = [f"column {i:03d}" for i in range(200)]
    found = table_passages(Table(names, []), 1500)
    assert all(len(p) <= 1500 for p in found)
    assert all(any(n in p for p in found) for n in names)


def test_text_alone_is_split_as_before():
    text = "One sentence here. " * 300
    assert split([(3, [Text(text)])]) == [(3, c) for c in split_text(text, 1500, 200)]


def test_text_around_a_table_is_split_on_its_own():
    assert split([(1, [Text("a"), Text("b"), T, Text("c")]), (2, [])]) == [
        (1, "a\n\nb"), (1, table_passages(T, 1500)[0]), (1, "c")]


def test_markdown_tables_become_blocks():
    md = "# Plans\n\nIntro.\n\n| Plan | Seats |\n|:--|--:|\n| Team | 25 |\n| Odd \\| one |\n\nAfter."
    assert markdown_blocks(md) == [
        Text("# Plans\n\nIntro."),
        Table(["Plan", "Seats"], [["Team", "25"], ["Odd | one", ""]], "Intro."), Text("After.")]


def test_extra_cells_join_the_last_one_and_empty_names_mean_none():
    md = "|  |  |\n|---|---|\n| 1 | 2 | 3 |"
    assert markdown_blocks(md) == [Table([], [["1", "2 | 3"]])]


def test_a_table_in_a_code_fence_is_text():
    md = "```\n| a | b |\n|---|---|\n| 1 | 2 |\n```"
    assert markdown_blocks(md) == [Text(md)]


def test_markdown_without_a_table_is_left_as_it_is():
    md = "Title\r\n---\r\n\r\na | b\r\nmore\r\n"
    assert markdown_blocks(md) == [Text(md.strip())]
    wide = "|a" * 101 + "|\n" + "|-" * 101 + "|"
    assert markdown_blocks(wide) == [Text(wide)]


def test_splitting_stops_once_a_document_has_too_many_passages(monkeypatch):
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS", "2")
    table = Table(["a"], [["word " * 200]] * 1000)
    assert len(split([(1, [table]), (2, [table])])) == 3  # one over: enough to refuse it


@pytest.mark.parametrize("md", [
    "a|b\n|-" + " " * 40_000 + "x",  # a delimiter line that almost is one
    "|a|\n|-|\n|" + "x" * 1_000_000 + "|",  # one very long cell
])
def test_a_hostile_line_is_read_quickly(md):
    started = time.perf_counter()
    markdown_blocks(md)
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize("line", ["a\n", "|\n", "a|"])
def test_reading_takes_little_more_memory_than_the_file(line):
    text = "| a | b |\n|---|---|\n" + "| 1 | 2 |\n" * 100 + line * (300_000 // len(line))
    tracemalloc.start()
    try:
        markdown_blocks(text)
        split([(0, [Text(text)])])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 12 * len(text)  # a list of the lines or words alone takes 25 to 60 times


def test_every_kind_of_line_break_ends_a_row():
    for end in ("\n", "\r\n", "\r", "\x0b", "\x85", "\u2028"):
        md = end.join(["Prices", "", "| a | b |", "|---|---|", "| 1 | 2 |", "", "End."])
        assert markdown_blocks(md) == [
            Text("Prices"), Table(["a", "b"], [["1", "2"]], "Prices"), Text("End.")]


@pytest.mark.parametrize("line,cells", [
    ("|", ["", ""]), ("||", ["", ""]), ("1|", ["1", ""]), ("|1|2|", ["1", "2"]),
    ("1|2||", ["1", "2|"]), (r"|1|2\||", ["1", "2|"]), (r"|1|2|3\|4", ["1", "2|3|4"])])
def test_the_pipes_of_a_row(line, cells):
    assert markdown_blocks(f"a|b\n-|-\n{line}") == [Table(["a", "b"], [cells])]


def test_tables_past_the_cell_bound_stay_text(monkeypatch):
    monkeypatch.setattr(passages, "_MAX_CELLS", 6)
    small, big = "| a | b |\n|---|---|\n| 1 | 2 |", "| c | d |\n|---|---|\n| 3 | 4 |"
    md = f"{small}\n\n{big}\n\nEnd."  # 4 cells each: the second does not fit
    assert markdown_blocks(md) == [Table(["a", "b"], [["1", "2"]]), Text(f"{big}\n\nEnd.")]


def test_inline_code_does_not_open_a_fence():
    md = "```x```\n\n| a |\n|---|\n| 1 |"
    assert markdown_blocks(md) == [Text("```x```"), Table(["a"], [["1"]], "```x```")]


def test_a_fence_line_is_not_a_caption():
    md = "```\ncode\n```\n| a |\n|---|\n| 1 |"
    assert markdown_blocks(md) == [Text("```\ncode\n```"), Table(["a"], [["1"]])]


def test_a_caption_alone_is_not_a_passage_of_its_own():
    assert split([(2, [Text("Plans  in 2026"), T])]) == [(2, p) for p in table_passages(T, 1500)]
    # Kept when the text says more, or when the table's names leave no room for the caption.
    assert split([(2, [Text("Intro.\nPlans in 2026"), T])])[0] == (2, "Intro.\nPlans in 2026")
    long = Table(["n" * 480, "b"], [["1", "2"]], "A caption " * 5)
    assert split([(1, [Text("A caption " * 5), long])])[0] == (1, ("A caption " * 5).strip())
