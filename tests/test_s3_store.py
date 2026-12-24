"""The small S3 client that keeps the backups. Render has no disk, so a storage
error taken for "no backup", or half a file taken for a whole one, loses data."""

import subprocess
import sys
from datetime import datetime, timezone

import pytest
import time_machine

from backend import s3_store
from backend.s3_store import S3Error, S3Store
from tests.s3_stand_in import Storage

SECRETS = {"bucket": "the-bucket", "key_id": "the-key-id", "secret": "the-secret"}


@pytest.fixture
def storage():
    found = Storage()
    yield found
    found.close()


@pytest.fixture
def waits():
    return []


@pytest.fixture
def store(storage, waits):
    return S3Store(endpoint=storage.endpoint, region="r", sleep=waits.append, **SECRETS)


@pytest.mark.parametrize("method", ["GET", "PUT"])
@pytest.mark.parametrize("key", ["app.db.enc", "my prefix/records.db.enc", "नेपाली/a+b.enc"])
def test_the_signature_equals_botocores(method, key):
    from botocore.auth import S3SigV4Auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    sha, host = "ab" * 32, "s3.us-west-004.backblazeb2.com"
    path = s3_store.object_path("the-bucket", key)
    headers = {"Content-MD5": "abc=", "x-amz-meta-sha256": sha} if method == "PUT" else {}
    with time_machine.travel(datetime(2026, 12, 24, 5, 6, 7, tzinfo=timezone.utc), tick=False):
        request = AWSRequest(method, f"https://{host}{path}", headers=dict(headers))
        request.headers["X-Amz-Content-SHA256"] = sha
        auth = S3SigV4Auth(Credentials("the-key-id", "the-secret"), "s3", "us-west-004")
        auth.payload = lambda _: sha
        auth.add_auth(request)
        ours = s3_store.sign(method, host, path, headers, sha, key_id="the-key-id",
                             secret="the-secret", region="us-west-004",
                             now=datetime.now(timezone.utc))
    assert ours["Authorization"] == request.headers["Authorization"]
    assert ours["x-amz-date"] == request.headers["X-Amz-Date"]


def test_small_objects_round_trip(store, storage):
    store.put_bytes("a folder/नेपाली+.json", b"{}")
    assert storage.objects == {"a folder/नेपाली+.json": b"{}"}
    assert store.get_bytes("a folder/नेपाली+.json") == b"{}"


def test_only_no_such_key_means_no_object(store, storage):
    assert store.get_bytes("missing") is None
    for status, code in ((404, "NoSuchBucket"), (404, ""), (403, "AccessDenied"),
                         (301, "PermanentRedirect"), (400, "Odd"), (204, "")):
        storage.script = [(status, code)]
        with pytest.raises(S3Error) as error:
            store.get_bytes("missing")
        assert (error.value.status, error.value.code) == (status, code)


def test_a_passing_fault_is_retried(store, storage, waits):
    storage.objects["k"] = b"v"
    storage.script = [lambda h: h.drop(), (503, "SlowDown"), (500, "InternalError"), (429, "")]
    assert store.get_bytes("k") == b"v"
    assert len(waits) == 4 and all(0 <= w <= 20 for w in waits)


def test_retry_after_is_followed_up_to_20_seconds(store, storage, waits):
    storage.objects["k"] = b"v"
    storage.script = [(503, "SlowDown", {"Retry-After": "7"}),
                      (503, "SlowDown", {"Retry-After": "900"}),
                      (503, "SlowDown", {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})]
    assert store.get_bytes("k") == b"v"
    assert waits[:2] == [7, 20] and 0 <= waits[2] <= 20


def test_it_gives_up_after_five_attempts(store, storage, waits):
    storage.script = [(503, "SlowDown")] * 9
    with pytest.raises(S3Error, match="S3 PUT failed: 503 SlowDown"):
        store.put_bytes("k", b"v")
    assert len(storage.requests) == 5 and len(waits) == 4


def test_a_refusal_is_not_retried(store, storage):
    storage.script = [(403, "SignatureDoesNotMatch")]
    with pytest.raises(S3Error):
        store.put_bytes("k", b"v")
    assert len(storage.requests) == 1


def test_errors_name_no_secret(store, storage, waits):
    storage.script = [(403, "AccessDenied")]
    with pytest.raises(S3Error) as refused:
        store.get_bytes("object-name")
    storage.script = [lambda h: h.drop()] * 5
    with pytest.raises(S3Error) as dropped:
        store.get_bytes("object-name")
    for text in (str(refused.value), repr(refused.value), str(dropped.value), repr(store)):
        assert not [s for s in (*SECRETS.values(), "object-name") if s in text]


@pytest.mark.parametrize("endpoint, region, host, expected", [
    ("https://s3.us-west-004.backblazeb2.com", "eu-1", "s3.us-west-004.backblazeb2.com", "eu-1"),
    ("https://s3.us-west-004.backblazeb2.com/", None, "s3.us-west-004.backblazeb2.com",
     "us-west-004"),
    ("https://minio.example:9000", "", "minio.example:9000", "us-east-1"),
    (None, "ap-south-1", "s3.ap-south-1.amazonaws.com", "ap-south-1"),
])
def test_the_region_and_host(endpoint, region, host, expected):
    store = S3Store(endpoint=endpoint, region=region, **SECRETS)
    assert (store.host, store.region) == (host, expected)


@pytest.mark.parametrize("endpoint", ["s3.example.com", "ftp://x", "https://x/path"])
def test_an_unusable_endpoint_is_refused_at_once(endpoint):
    with pytest.raises(ValueError, match="BACKUP_S3_ENDPOINT"):
        S3Store(endpoint=endpoint, region="r", **SECRETS)


def test_importing_it_loads_no_heavy_library():
    code = ("import sys, backend.s3_store; print([m for m in ('boto3', 'botocore', 'urllib3', "
            "'requests', 'httpx') if m in sys.modules])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True).stdout.strip() == "[]"
