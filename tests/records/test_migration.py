"""The one-time copy of chat's journal and tracker records into records."""

import json

import pytest

from backend import sqlcipher
from backend.records import journal, legacy_import, store, trackers
from scripts import migrate_records


@pytest.fixture
def chat_db(tmp_path, monkeypatch):
    """A chat database with the old journal and tracker tables, as deployed."""
    monkeypatch.setenv("DATABASE_KEY", "migration-key")
    path = str(tmp_path / "app.db")
    conn = sqlcipher.connect(path)
    with conn:
        conn.executescript("""
            CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER,
                kind TEXT, title TEXT, content TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE journal_details (item_id INTEGER PRIMARY KEY, event_date TEXT,
                category TEXT, tags TEXT);
            CREATE TABLE item_vectors (item_id INTEGER PRIMARY KEY, model TEXT,
                dimensions INTEGER, content_hash TEXT, vector BLOB);
            CREATE TABLE tracker_records (record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER, category TEXT, event_date TEXT, note TEXT,
                conversation_id INTEGER, source_hash TEXT, created_at INTEGER);
            CREATE TABLE tracker_amounts (record_id INTEGER, unit TEXT, amount_x100 INTEGER);
        """)
        conn.execute("INSERT INTO items VALUES (5, 1, 'note', 'N', 'not copied', '2026-12-01 10:00:00')")
        conn.execute("INSERT INTO items VALUES (9, 1, 'journal', 'Run', 'Ran 5km.', '2026-12-01 10:00:00')")
        conn.execute("INSERT INTO journal_details VALUES (9, '2026-12-01', 'personal', ?)",
                     (json.dumps(["run"]),))
        conn.execute("INSERT INTO item_vectors VALUES (9, 'm', 1, 'h', x'0000803f')")
        conn.execute("INSERT INTO tracker_records VALUES (42, 2, 'food', '2026-12-02', 'lunch', 3, 's', 1700000000)")
        conn.execute("INSERT INTO tracker_amounts VALUES (42, 'money', 45000)")
    conn.close()
    return path


def test_migration_copies_everything_once_keeping_ids(chat_db, tmp_path, monkeypatch):
    target = str(tmp_path / "records.db")
    counts = legacy_import.migrate(chat_db, target)
    assert counts == {"journal": 1, "vectors": 1, "trackers": 1, "amounts": 1}
    monkeypatch.setattr(store, "DB_PATH", target)
    [entry] = journal.get_entries(1, [9])
    assert (entry["title"], entry["tags"], entry["event_date"]) == ("Run", ["run"], "2026-12-01")
    assert journal.get_entries(1, [5]) == []  # notes stay in chat
    record = trackers.get(2, 42)
    assert record["amounts"] == [{"unit": "money", "amount_x100": 45000}]
    assert record["conversation_id"] == 3
    # New ids come after the copied ones.
    assert trackers.create(2, {**{k: record[k] for k in ("category", "event_date", "note")},
                               "amounts": record["amounts"]}, "k")["record_id"] > 42


def test_migration_refuses_a_second_run(chat_db, tmp_path, monkeypatch):
    target = str(tmp_path / "records.db")
    monkeypatch.setenv("DB_PATH", chat_db)
    monkeypatch.setenv("RECORDS_DB_PATH", target)
    assert migrate_records.main([]) == 0
    assert migrate_records.main([]) == 1
    assert migrate_records.main(["--if-needed"]) == 0
    monkeypatch.setattr(store, "DB_PATH", target)
    assert trackers.list_records(2)[1] == 1  # copied once
    assert legacy_import.import_from_chat_db(chat_db) is None
