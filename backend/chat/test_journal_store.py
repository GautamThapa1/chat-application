"""Journal entry storage."""

from datetime import date

import pytest

from backend.chat.grpc_test_support import make_user
from backend.chat import db, journal, text_items, vectors


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "journal.db"))
    monkeypatch.setenv("DATABASE_KEY", "journal-test-key")
    db.init_db()
    return make_user("journal_user", "correct-horse")


def fields(title="Proposal", day="2026-12-04", category="work", tags=(), content="Done."):
    return {"title": title, "content": content, "event_date": day,
            "category": category, "tags": list(tags)}


def save(user_id, **kwargs):
    conn = db.get_connection()
    try:
        with conn:
            return journal.save_entry(conn, user_id, fields(**kwargs))
    finally:
        conn.close()


def query(sql, *args):
    conn = db.get_connection()
    try:
        with conn:
            return [tuple(row) for row in conn.execute(sql, args).fetchall()]
    finally:
        conn.close()


def test_old_database_keeps_notes_memories_ids_and_vectors(user):
    note = db.save_note(user, "N", "body")
    gone = db.save_note(user, "gone", "body")
    db.delete_note(user, gone)
    # Put the table back the way it was before journals.
    conn = db.get_connection()
    conn.execute("PRAGMA foreign_keys = OFF")
    with conn:
        conn.execute("""CREATE TABLE old (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            kind TEXT NOT NULL CHECK (kind IN ('note', 'memory')),
            title TEXT NOT NULL, content TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("INSERT INTO old SELECT * FROM items")
        conn.execute("DROP TABLE items")
        conn.execute("ALTER TABLE old RENAME TO items")
        conn.execute("UPDATE sqlite_sequence SET seq = ? WHERE name = 'items'", (gone,))
        conn.execute(
            "INSERT INTO item_vectors VALUES (?, 'm', 1, 'h', x'00000000')", (note,))
    conn.close()

    db.init_db()
    db.init_db()

    assert [n["id"] for n in db.search_notes(user, "")] == [note]
    assert query("SELECT item_id FROM item_vectors") == [(note,)]
    assert query("SELECT item_id FROM item_embedding_jobs") == [(note,)]
    assert save(user) > gone  # a used id is never reused
    assert query("PRAGMA foreign_key_check") == []
    db.delete_note(user, note)
    assert query("SELECT item_id FROM item_vectors") == []  # cascade still works


def test_save_and_get(user):
    entry = journal.get_entry(user, save(user, tags=["client"]))
    assert (entry["title"], entry["event_date"], entry["category"], entry["tags"]) == (
        "Proposal", "2026-12-04", "work", ["client"])
    assert entry["created_at"]


def test_tags_are_lowercased_deduped_and_capped():
    cleaned = journal.validate_fields(fields(tags=["A", "a ", "b", "c", "d", "e", "f", " "]))
    assert cleaned["tags"] == ["a", "b", "c", "d", "e"]


@pytest.mark.parametrize("change", [
    {"category": "other"}, {"title": " "}, {"content": ""}, {"day": "soon"},
    {"title": "x" * 201},
])
def test_bad_fields_are_refused(change):
    with pytest.raises(db.InvalidInput):
        journal.validate_fields(fields(**change))


def test_matching_by_date_is_inclusive(user):
    ids = [save(user, day=f"2026-11-{n:02}", title=f"D{n}") for n in (1, 15, 30)]
    save(user, day="2026-12-01")
    assert journal.matching_ids(user, date(2026, 11, 1), date(2026, 11, 30)) == ids[::-1]


def test_category_filter(user):
    work = save(user)
    save(user, category="personal")
    assert journal.matching_ids(user, None, None, category="work") == [work]


def test_all_matches_are_returned_past_50_in_stable_order(user):
    ids = [save(user, title=f"E{n}") for n in range(120)]
    assert journal.matching_ids(user, None, None) == ids[::-1]
    assert [e["id"] for e in journal.get_entries(user, [ids[5], 999999, ids[1]])] == [
        ids[5], ids[1]]


def test_topic_ranks_matching_entry_first(user):
    cafe = save(user, title="New café", content="Great coffee", day="2026-01-01")
    save(user, title="Proposal", content="Sent it")
    assert journal.matching_ids(user, None, None, topic="coffee")[0] == cafe


def test_tags_count_for_topic(user):
    tagged = save(user, tags=["gym"], day="2026-01-01")
    save(user)
    assert journal.matching_ids(user, None, None, topic="gym")[0] == tagged


def test_edit_requeues_embedding_and_changes_version(user):
    entry = save(user)
    query("DELETE FROM item_embedding_jobs")
    before = journal.entry_version(journal.get_entry(user, entry))
    after = journal.update_entry(user, entry, {"content": "New text"})
    assert after["content"] == "New text" and journal.entry_version(after) != before
    assert query("SELECT item_id FROM item_embedding_jobs") == [(entry,)]


def test_delete_removes_details(user):
    entry = save(user)
    assert journal.delete_entry(user, entry)
    assert query("SELECT * FROM journal_details") == []
    assert journal.get_entry(user, entry) is None


def test_another_user_sees_nothing(user):
    entry = save(user)
    other = make_user("other", "correct-horse")
    assert journal.get_entry(other, entry) is None
    assert journal.matching_ids(other, None, None) == []
    assert journal.update_entry(other, entry, {"content": "x"}) is None
    assert journal.delete_entry(other, entry) is False
    assert db.search_notes(user, "") == []  # an entry is not a note
    assert text_items.KINDS["journal"] is journal.JOURNAL


def test_topic_search_keeps_entries_that_have_no_current_embedding(user):
    from backend.llm.embeddings import note_content_hash

    def embed(entry_id, vector):
        entry = journal.get_entry(user, entry_id)
        query(
            "INSERT INTO item_vectors VALUES (?, 'm', ?, ?, ?)", entry_id, len(vector),
            note_content_hash(entry["title"], entry["content"]), vectors.pack(vector))

    far = save(user, title="Taxes", content="Filed them", day="2026-12-04")
    new = save(user, title="Espresso bar", content="Lovely", day="2026-01-01")
    newer = save(user, title="Walk", content="Park", day="2026-02-01")
    stale = save(user, title="Old text", content="x", day="2025-01-01")
    size = 768
    embed(far, [1.0] + [0.0] * (size - 1))
    embed(stale, [1.0] + [0.0] * (size - 1))
    query("UPDATE item_vectors SET content_hash = 'old' WHERE item_id = ?", stale)

    found = journal.matching_ids(
        user, None, None, topic="coffee shops",
        query_vector=[1.0] + [0.0] * (size - 1), model="m")

    assert found == [far, newer, new, stale]  # ranked first, then the rest by date
    assert journal.matching_ids(
        user, date(2026, 1, 1), date(2026, 1, 31), topic="coffee",
        query_vector=[1.0] * size, model="m") == [new]  # filters still apply
