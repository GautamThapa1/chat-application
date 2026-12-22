"""Keyword matching shared by records and the RAG service."""

from backend.text_match import keyword_score


def test_a_whole_phrase_scores_one():
    assert keyword_score("green tea", "Drinks", "I like Green Tea.") == 1.0
    assert keyword_score("drinks", "Drinks", "") == 1.0


def test_otherwise_the_share_of_words_that_appear():
    assert keyword_score("green coffee", "", "I like green tea.") == 0.5
    assert keyword_score("coffee milk", "", "I like green tea.") == 0.0


def test_plurals_match():
    assert keyword_score("tomatoes watered", "", "watered one tomato") == 1.0
    assert keyword_score("boxes red", "", "a red box") == 1.0


def test_stop_words_alone_and_blank_queries_score_nothing():
    assert keyword_score("what about the", "", "It was red.") == 0.0
    assert keyword_score("  ", "a", "b") == 0.0
