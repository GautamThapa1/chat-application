import pytest

from backend.llm.chunking import split_text


def test_short_text_is_one_chunk():
    assert split_text("  one short line ", 100) == ["one short line"]


def test_long_text_splits_at_boundaries_within_max_chars():
    text = "First paragraph here.\n\nSecond one is a bit longer. It has two sentences.\n\n" \
           + "word " * 40
    chunks = split_text(text, 40)
    assert len(chunks) > 3
    assert all(0 < len(c) <= 40 for c in chunks)
    assert chunks[0] == "First paragraph here."  # paragraph boundary kept
    assert "Second one is a bit longer." in chunks  # then sentences
    assert " ".join(" ".join(chunks).split()) == " ".join(text.split())  # nothing lost
    assert all(len(c) <= 7 for c in split_text("x" * 30, 7))  # even a word with no break


def test_overlap_repeats_the_tail():
    words = " ".join(f"w{i:02d}" for i in range(30))
    chunks = split_text(words, 40, overlap=10)
    assert len(chunks) > 2
    assert all(len(c) <= 40 for c in chunks)
    for before, after in zip(chunks, chunks[1:]):
        shared = after.split()[0]
        assert shared in before.split()[-3:]


def test_blank_text_gives_no_chunks():
    assert split_text("", 10) == []
    assert split_text(" \n\t ", 10) == []
    with pytest.raises(ValueError):
        split_text("abc", 10, overlap=10)
