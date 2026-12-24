"""The check run by hand against the real storage, here against a stand-in."""

import pytest

from scripts import check_backup_storage as check
from tests.s3_stand_in import Storage


@pytest.fixture
def storage(monkeypatch):
    found = Storage()
    for name, value in (("BUCKET", "the-bucket"), ("ENDPOINT", found.endpoint), ("REGION", "r"),
                        ("KEY_ID", "the-id"), ("SECRET", "the-secret"), ("PREFIX", "live/")):
        monkeypatch.setenv(f"BACKUP_S3_{name}", value)
    monkeypatch.setattr(check, "SIZES", {"empty": 0, "1 KB": 1000, "9 MB": 9_000_000})
    monkeypatch.setattr(check, "load_dotenv", lambda *args: None)
    yield found
    found.close()


def live(storage):
    for name in check.LIVE:
        storage.objects[f"live/{name}"] = name.encode() * 1000
    return dict(storage.objects)


def test_roundtrip_deletes_only_its_own_objects(storage, capsys, monkeypatch):
    before = live(storage)
    # The stand-in checks no signature, so the wrong-secret check is scripted.
    monkeypatch.setattr(check, "refuses_a_wrong_secret", lambda: True)
    assert check.main(["roundtrip"]) == 0, capsys.readouterr().out
    assert storage.objects == before
    assert not any(storage.versions.values()), "old versions cost storage too"
    touched = {r["path"] for r in storage.requests if r["method"] != "GET"}
    assert touched and all(p.startswith("/the-bucket/s3-client-check/") for p in touched)


def test_roundtrip_cleans_up_after_a_failure(storage, monkeypatch, capsys):
    monkeypatch.setattr(check, "refuses_a_wrong_secret", lambda: False)
    assert check.main(["roundtrip"]) == 1
    assert storage.objects == {}


def test_what_cannot_be_deleted_is_said(storage, capsys, monkeypatch):
    monkeypatch.setattr(check, "refuses_a_wrong_secret", lambda: True)

    def no_delete(self, **kwargs):
        raise RuntimeError("the-bucket")

    real = check.Boto3Store.__init__

    def init(self, **kwargs):
        real(self, **kwargs)
        monkeypatch.setattr(self._client, "delete_object", lambda **kw: no_delete(self))

    monkeypatch.setattr(check.Boto3Store, "__init__", init)
    assert check.main(["roundtrip"]) == 1
    out = capsys.readouterr().out
    assert "could not delete" in out and "s3-client-check/" in out and "the-bucket" not in out


def test_a_crash_is_a_failure_that_still_cleans_up(storage, capsys, monkeypatch):
    monkeypatch.setattr(check, "refuses_a_wrong_secret", lambda: 1 / 0)
    assert check.main(["roundtrip"]) == 1
    assert storage.objects == {} and "stopped: ZeroDivisionError" in capsys.readouterr().out


def test_a_wrong_secret_must_be_refused_not_taken_as_missing(storage):
    storage.script = [(403, "SignatureDoesNotMatch")]
    assert check.refuses_a_wrong_secret() is True
    assert check.refuses_a_wrong_secret() is False  # "no such key" is the dangerous answer


def test_read_live_only_reads_and_says_no_secret(storage, capsys):
    before = live(storage)
    assert check.main(["read-live"]) == 0
    assert storage.objects == before
    assert {r["method"] for r in storage.requests} == {"GET"}
    out = capsys.readouterr().out
    assert out.count("ok") >= len(check.LIVE)
    assert not [s for s in ("the-bucket", "the-id", "the-secret") if s in out]


def test_a_missing_live_backup_is_said_not_passed_over(storage, capsys):
    live(storage)
    del storage.objects["live/rag.db.enc"]
    assert check.main(["read-live"]) == 0
    assert "rag.db.enc: not in the storage" in capsys.readouterr().out
    storage.objects.clear()
    assert check.main(["read-live"]) == 1  # none at all: the wrong place


def test_a_difference_exits_with_1(storage, capsys, monkeypatch):
    live(storage)
    real = check.digest
    calls = iter(range(100))
    monkeypatch.setattr(check, "digest", lambda path: f"{real(path)}{next(calls)}")
    assert check.main(["read-live"]) == 1
    assert "DIFFERENT" in capsys.readouterr().out
