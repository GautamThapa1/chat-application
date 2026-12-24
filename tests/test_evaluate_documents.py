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


def test_the_hard_cases_are_complete():
    cases = ev.load_cases()
    pages = [page for doc in cases["documents"] for page in doc["pages"]]
    assert len(cases["hard"]) == 20
    for case in cases["hard"]:
        assert len(case["quotes"]) == (2 if case["kind"] == "two" else 1)
        for quote in case["quotes"]:
            assert sum(quote in page for page in pages) == 1, case["question"]
    asked = cases["hard"] + cases["answerable"]
    assert all(len(case["also"]) == 2 for case in asked)
    assert set(cases["unanswerable_also"]) == set(cases["unanswerable"])


def test_other_wordings_add_passages_but_the_question_weighs_double():
    row = {"vector": [["a", 0.8]], "keyword": [["a", 0.7]], "also": [
        {"vector": [["b", 0.9], ["a", 0.6]], "keyword": []},
        {"vector": [["b", 0.9], ["low", 0.1]], "keyword": [["b", 1.0]]}]}
    assert ev.expanded(row, 0.5, 0.5) == ["a", "b"]
    assert ev.expanded({**row, "vector": [], "keyword": []}, 0.5, 0.5) == ["b", "a"]
    assert ev.expanded({k: row[k] for k in ("vector", "keyword")}, 0.5, 0.5) == ["a"]


def test_a_two_part_question_needs_both_passages_in_the_top_k():
    assert ev.all_found_rate([["a", "x", "b"], ["a", "x"]], [["a", "b"], ["a", "b"]], 5) == 0.5
    assert ev.all_found_rate([["a", "x", "b"]], [["a", "b"]], 2) == 0.0


def test_collect_scores_each_wording_and_reuses_a_saved_question():
    cases = {"documents": [{"title": "Lease", "pages": ["Rent is due.", "No dogs."]}],
             "answerable": [{"question": "rent", "quote": "Rent", "also": ["dogs"]}],
             "hard": [{"kind": "two", "question": "rent dogs", "quotes": ["Rent", "dogs"], "also": []}],
             "unanswerable": ["cup"], "unanswerable_also": {"cup": ["rent"]}}
    asked = []

    def embed(text, task_type):
        asked.append(text)
        return [float(n == ("dogs" in text)) for n in range(768)]

    saved = {"answerable": [{"question": "rent", "vector": [["Lease#1", 0.9]], "keyword": []}],
             "unanswerable": []}
    data = ev.collect(cases, embed, saved)
    assert data["answerable"][0]["vector"] == [["Lease#1", 0.9]] and "rent dogs" in asked
    assert data["answerable"][0]["also"][0]["vector"][0][0] == "Lease#2"
    assert data["hard"][0]["expect"] == ["Lease#1", "Lease#2"] and data["hard"][0]["kind"] == "two"
    assert len(data["unanswerable"][0]["also"]) == 1
    assert asked.count("rent") == 1  # only as the unanswerable question's other wording


def test_the_scores_and_what_search_returns_agree():
    cases = {"documents": [{"title": "Lease", "pages": ["Rent is due.", "No dogs."]}],
             "answerable": [{"question": "rent", "quote": "Rent"}], "unanswerable": ["cup"]}
    axis = {"r": 0, "d": 1, "c": 2}

    def embed(text, task_type):
        word = next(w for w in ("dogs", "Rent", "rent", "cup") if w in text)
        return [float(n == axis[word[0].lower()]) for n in range(768)]

    before = ev.document_text.extract
    scores = ev.collect(cases, embed)
    (row,) = scores["answerable"]
    assert row["expect"] == "Lease#1" and row["vector"][0] == ["Lease#1", 1.0]
    assert ev.found(cases, embed) == {"rent": ["Lease#1"], "cup": []}
    assert ev.document_text.extract is before  # put back


PLANS = ("Plans\n\n| Plan | Price | Seats |\n| --- | --- | --- |\n"
         "| Basic | 10 |  |\n| Team |  | 25 |\n| A \\| B \\\\ | 1 | 2 |")


def test_a_cell_is_found_only_in_its_row_and_under_its_name():
    assert ev.cell_found([PLANS], "Team", "Seats", "25")
    assert ev.cell_found([PLANS], "Team", "Price", "")
    assert ev.cell_found([PLANS], "A | B \\", "Seats", "2")
    assert not ev.cell_found([PLANS], "Team", "Price", "25")
    assert not ev.cell_found([PLANS], "Basic", "Seats", "25")
    assert not ev.cell_found(["Plan Price Seats\nTeam 25"], "Team", "Seats", "25")
    assert not ev.cell_found(["| Team |  | 25 |"], "Team", "Seats", "25")  # no names


def test_plain_text_can_mention_an_answer_without_cells():
    case = {"row": "Team", "column": "Seats", "value": "25"}
    assert ev.mentions(case, "Plan Price Seats\nTeam 25") and ev.mentions(case, PLANS)
    assert not ev.mentions(case, "Basic 10")
    assert ev.mentions({"quote": "rent is due"}, "the rent\nis due")


def test_the_top_passages_use_the_services_cut_offs():
    stored = [("a", "rent is due", [1.0, 0.0]), ("b", "nothing alike", [0.0, 1.0])]
    assert ev._top("rent due", [1.0, 0.0], stored) == ["rent is due"]


def test_every_table_question_has_its_answer_whole_in_a_passage():
    cases = ev.load_cases(ev.TABLE_CASES_PATH)["cases"]
    assert len(cases) == 24
    texts = [text for _, _, text in ev.table_passages(True)]
    assert [case["question"] for case in cases if not ev.answered(case, texts)] == []
