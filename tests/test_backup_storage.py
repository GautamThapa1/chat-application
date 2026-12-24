"""The backups over a real HTTP storage stand-in, with either client."""

import os
import subprocess
import sys
import time

import pytest

from backend import db_backup, sqlcipher
from backend.s3_store import S3Error, S3Store
from tests.s3_stand_in import Storage

SECRETS = {"bucket": "b", "key_id": "k", "secret": "s", "region": "r"}
CLIENTS = [S3Store, db_backup.Boto3Store]


@pytest.fixture
def storage():
    found = Storage()
    yield found
    found.close()


@pytest.fixture(autouse=True)
def database_key(monkeypatch):
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")


class Service:
    """One service's database file and its backup, on its own empty disk."""

    def __init__(self, folder, store):
        folder.mkdir()
        self.path = str(folder / "notes.db")
        pause = getattr(store, "sleep", None)
        self.backup = db_backup.DatabaseBackup(
            store, name="notes.db", owner_name="notes-owner.json",
            path=lambda: self.path, connect=self.connect)
        if pause not in (None, time.sleep):  # client() below asked for none
            store.sleep = pause

    def connect(self):
        import sqlcipher3
        conn = sqlcipher3.connect(self.path)
        sqlcipher.apply_key(conn, sqlcipher.database_key())
        return conn

    def write(self, text):
        conn = self.connect()
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS notes (text TEXT)")
            conn.execute("INSERT INTO notes VALUES (?)", (text,))
        conn.close()

    def notes(self):
        conn = self.connect()
        try:
            return [row[0] for row in conn.execute("SELECT text FROM notes")]
        finally:
            conn.close()


def client(kind, storage):
    waiting = {"sleep": lambda seconds: None} if kind is S3Store else {}
    return kind(endpoint=storage.endpoint, **SECRETS, **waiting)


@pytest.mark.parametrize("reader", CLIENTS)
@pytest.mark.parametrize("writer", CLIENTS)
def test_each_client_restores_the_others_backup(storage, tmp_path, writer, reader):
    before = Service(tmp_path / "before", client(writer, storage))
    before.backup.restore_and_claim()
    before.write("keep me")
    assert before.backup.backup_now() is True
    after = Service(tmp_path / "after", client(reader, storage))
    after.backup.restore_and_claim()
    assert after.notes() == ["keep me"]
    after.write("and me")
    assert after.backup.backup_now() is True
    assert before.backup.backup_now() is False  # nothing new
    before.write("too late")
    assert before.backup.backup_now() is False  # the newer one owns the backup


@pytest.mark.parametrize("fault", ["AccessDenied", "NoSuchBucket", "cut off", "down"])
def test_a_storage_fault_at_start_refuses_to_start(storage, tmp_path, fault):
    storage.objects["notes.db.enc"] = b"x" * 1000

    def cut_off(handler):
        handler.send_response(200)
        handler.send_header("Content-Length", "1000")
        handler.end_headers()
        handler.wfile.write(b"x" * 300)
        handler.wfile.flush()
        handler.drop()

    storage.script = {"AccessDenied": [(403, "AccessDenied")],
                      "NoSuchBucket": [(404, "NoSuchBucket")],
                      "cut off": [cut_off] * 5, "down": [(503, "SlowDown")] * 5}[fault]
    service = Service(tmp_path / "new", client(S3Store, storage))
    with pytest.raises(S3Error):
        service.backup.restore_and_claim()
    assert os.listdir(tmp_path / "new") == []
    assert {r["method"] for r in storage.requests} == {"GET"}, "must not touch the backup"


def test_a_failed_backup_keeps_the_old_one_and_is_tried_again(storage, tmp_path):
    service = Service(tmp_path / "one", client(S3Store, storage))
    service.backup.restore_and_claim()
    service.write("first")
    service.backup.backup_now()
    good = storage.objects["notes.db.enc"]
    service.write("second")
    storage.script = [(503, "SlowDown")] * 5  # the owner check
    with pytest.raises(S3Error):
        service.backup.backup_now()
    storage.script = [lambda h: h.answer(200, storage.objects["notes-owner.json"]),
                      *[(500, "InternalError")] * 5]
    with pytest.raises(S3Error):
        service.backup.backup_now()
    assert storage.objects["notes.db.enc"] == good
    assert os.listdir(tmp_path / "one") == ["notes.db"], "no snapshot left behind"
    assert service.backup.backup_now() is True
    assert storage.objects["notes.db.enc"] != good


@pytest.mark.parametrize("value, kind", [
    (None, S3Store), ("", S3Store), ("small", S3Store), ("boto3", db_backup.Boto3Store)])
def test_the_setting_chooses_the_client(monkeypatch, storage, value, kind):
    settings(monkeypatch.setenv, storage)
    monkeypatch.delenv("BACKUP_S3_CLIENT", raising=False)
    if value is not None:
        monkeypatch.setenv("BACKUP_S3_CLIENT", value)
    assert type(db_backup.from_env(lambda store, **rest: store)) is kind


def test_an_unknown_client_is_refused(monkeypatch, storage):
    settings(monkeypatch.setenv, storage)
    monkeypatch.setenv("BACKUP_S3_CLIENT", "boto4")
    with pytest.raises(RuntimeError, match="BACKUP_S3_CLIENT"):
        db_backup.from_env(lambda store, **rest: store)


def settings(put, storage):
    for name, value in (("BUCKET", "b"), ("ENDPOINT", storage.endpoint), ("REGION", "r"),
                        ("KEY_ID", "k"), ("SECRET", "s")):
        put(f"BACKUP_S3_{name}", value)


def test_the_default_never_loads_boto3(storage, tmp_path):
    env = dict(os.environ, DATABASE_KEY="k")
    env.pop("BACKUP_S3_CLIENT", None)
    settings(env.__setitem__, storage)
    code = """
import sys
from backend import db_backup, sqlcipher
import sqlcipher3
def connect():
    conn = sqlcipher3.connect(sys.argv[1]); sqlcipher.apply_key(conn, "k"); return conn
backup = db_backup.from_env(lambda store, **rest: db_backup.DatabaseBackup(
    store, name="x.db", owner_name="o.json", path=lambda: sys.argv[1], connect=connect, **rest))
backup.restore_and_claim()
conn = connect(); conn.execute("CREATE TABLE t (a)"); conn.commit(); conn.close()
print(backup.backup_now(), "boto3" in sys.modules, "botocore" in sys.modules)
"""
    run = subprocess.run([sys.executable, "-c", code, str(tmp_path / "x.db")], env=env,
                         capture_output=True, text=True)
    assert run.stdout.split() == ["True", "False", "False"], run.stderr


# ---------- found in review ----------

def test_a_failed_restore_of_the_kept_pdfs_never_replaces_their_backup(
        storage, tmp_path, monkeypatch):
    """RAG goes on without the PDFs, and deploy/start.sh starts it again in the
    same container: that start must restore, not back up an empty file."""
    from backend.rag import documents, files, store
    from backend.rag import main as rag_main

    settings(monkeypatch.setenv, storage)
    monkeypatch.delenv("BACKUP_S3_CLIENT", raising=False)
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "rag.db"))
    monkeypatch.setattr(documents, "keys", lambda: ["key"])
    real = str(tmp_path / "rag-files.db")

    def start(script=()):
        monkeypatch.setattr(files, "DB_PATH", real)  # as main() sets it
        storage.script = list(script)
        return rag_main._open_files()

    first = start()
    assert files.keep(1, "key", b"%PDF-kept") and first.backup_now()
    good = storage.objects["rag-files.db.enc"]
    os.unlink(real)

    assert start([(403, "AccessDenied")]) is None
    assert not os.path.exists(real)
    assert files.keep(1, "other", b"%PDF-new"), "a PDF can still be kept for this run"
    again = start()
    assert files.read(1, "key") == b"%PDF-kept"
    again.backup_now()
    assert len(storage.objects["rag-files.db.enc"]) >= len(good)

    # Restored, but not claimed: the restored file stays in use.
    os.unlink(real)
    ok = lambda h: h.answer(200, storage.objects["rag-files.db.enc"])
    assert start([ok, (403, "AccessDenied")]) is None
    assert files.read(1, "key") == b"%PDF-kept"


@pytest.mark.parametrize("damage", ["empty", "one byte", "cut"])
def test_a_damaged_backup_without_a_hash_is_refused(storage, tmp_path, damage):
    service = Service(tmp_path / "one", client(db_backup.Boto3Store, storage))
    service.backup.restore_and_claim()
    for n in range(40):
        service.write(f"{n}" * 1000)
    service.backup.backup_now()
    data = bytearray(storage.objects["notes.db.enc"])
    data[len(data) // 2] ^= 1
    storage.objects["notes.db.enc"] = {"empty": b"", "one byte": bytes(data),
                                       "cut": bytes(data[:len(data) // 3])}[damage]
    storage.meta.clear()
    fresh = Service(tmp_path / "new", client(S3Store, storage))
    with pytest.raises(RuntimeError, match="damaged|cannot be opened"):
        fresh.backup.restore_and_claim()
    assert os.listdir(tmp_path / "new") == []


def test_stopping_does_not_wait_out_the_retry_pauses(storage, tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr("backend.s3_store.random.random", lambda: 1.0)
    service = Service(tmp_path / "one", S3Store(endpoint=storage.endpoint, **SECRETS))
    service.backup._interval = 0.01
    service.backup.restore_and_claim()
    service.write("first")
    failing = threading.Event()

    def down(handler):
        failing.set()
        handler.answer(503, b"<Error><Code>SlowDown</Code></Error>", {"Retry-After": "20"})

    storage.script = [down]
    service.backup.start()
    assert failing.wait(5)
    service.write("last")
    started = time.monotonic()
    service.backup.stop()
    assert time.monotonic() - started < 5
    fresh = Service(tmp_path / "new", client(S3Store, storage))
    fresh.backup.restore_and_claim()
    assert fresh.notes() == ["first", "last"]
