"""Keyword matching and the relevance cutoff for memories and notes, as the
agent's tools reach them in records (plan 2b)."""

from tests import records_data
import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db
from backend.records import items as record_items
from backend.records import search as search_text

MODEL = "test-embedding"


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "search.db"))
    monkeypatch.setenv("DATABASE_KEY", "search-test-key")
    db.init_db()
    return make_user("search_user", "correct-horse")


SEEDS = [
    ("Backend", "My backend uses FastAPI"),
    ("Database", "The project database is SQLite"),
    ("Garden", "I grow tomatoes on the balcony"),
]


def seed(kind, user):
    save = records_data.save_memory if kind == "memory" else records_data.save_note
    return [save(user, title, content) for title, content in SEEDS]


def keyword(kind, user, text):
    search = records_data.search_memories if kind == "memory" else records_data.search_notes
    return [row["title"] for row in search(user, text)]


@pytest.mark.parametrize("kind", ["memory", "note"])
@pytest.mark.parametrize(("question", "expected"), [
    ("backend framework", ["Backend"]),
    ("what is my database", ["Database"]),
    ("tomato plants", ["Garden"]),
    ("FastAPI", ["Backend"]),
    ("my backend uses", ["Backend"]),
    ("the project database backend", ["Database", "Backend"]),
    ("favourite holiday", []),
    ("what do I do with it", []),
])
def test_keyword_search_matches_words_and_ranks_by_how_many(user, kind, question, expected):
    seed(kind, user)

    assert keyword(kind, user, question) == expected


def test_listing_notes_still_returns_everything(user):
    seed("note", user)

    assert len(records_data.search_notes(user, "")) == 3


def test_short_words_do_not_match_inside_longer_ones(user):
    records_data.save_note(user, "Career", "Interested in category theory")

    assert records_data.search_notes(user, "car cat") == []


def index(kind, user, record_id, title, content, vector):
    assert record_items.store_embedding(kind, user, record_id, vector, MODEL,
                                        search_text.content_hash(title, content))


def hybrid(kind, user, text, vector):
    remote = records_data.remote(user)
    search = remote.search_memories_hybrid if kind == "memory" else remote.search_notes_hybrid
    return [row["title"] for row in search(user, text, vector, MODEL)]


@pytest.mark.parametrize("kind", ["memory", "note"])
def test_cutoff_drops_unrelated_meaning_matches_only(user, monkeypatch, kind):
    ids = seed(kind, user)
    for record_id, (title, content), vector in zip(ids, SEEDS, ([1.0, 0.0], [0.0, 1.0], [-1.0, 0.0])):
        index(kind, user, record_id, title, content, vector)

    # Off by default: every indexed item still comes back.
    assert len(hybrid(kind, user, "zzz", [1.0, 0.0])) == 3

    monkeypatch.setattr(search_text, "MIN_SIMILARITY", 0.5)
    assert hybrid(kind, user, "zzz", [1.0, 0.0]) == ["Backend"]
    # A word match is kept however low its similarity.
    assert hybrid(kind, user, "tomatoes", [1.0, 0.0]) == ["Backend", "Garden"]
