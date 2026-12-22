"""The documents evaluation's own sums and cases."""

from scripts import evaluate_documents as ev


def test_hit_rate_counts_right_passages_in_the_top_k():
    ranked = [["a", "b"], ["x", "y", "b"], []]
    assert ev.hit_rate(ranked, ["b", "b", "b"], k=2) == 1 / 3
    assert ev.hit_rate(ranked, ["b", "b", "b"], k=3) == 2 / 3
    assert ev.hit_rate([], []) == 0.0


def test_false_find_rate_is_the_share_that_returned_anything():
    assert ev.false_find_rate([["a"], [], [], []]) == 0.25
    assert ev.false_find_rate([]) == 0.0


def test_cutoffs_are_applied_to_each_side_before_merging():
    row = {"vector": [["a", 0.8], ["b", 0.5]], "keyword": [["b", 1.0], ["c", 0.2]]}
    assert ev.ranked(row, "both", 0, 0)[0] == "b"
    assert ev.ranked(row, "both", 0.6, 0.5) == ["a", "b"]
    assert ev.ranked(row, "vector", 0.6, 0) == ["a"]
    assert ev.ranked(row, "keyword", 0, 0.5) == ["b"]


def test_the_cases_are_complete():
    cases = ev.load_cases()
    pages = [page for doc in cases["documents"] for page in doc["pages"]]
    assert 4 <= len(cases["documents"]) <= 6
    assert len(cases["answerable"]) >= 20
    assert len(cases["unanswerable"]) >= 10
    for case in cases["answerable"]:  # each quote names exactly one passage
        assert sum(case["quote"] in page for page in pages) == 1, case["question"]
