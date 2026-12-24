"""The small S3 client that keeps the backups. Render has no disk, so a storage
error taken for "no backup", or half a file taken for a whole one, loses data."""

import subprocess
import sys
import time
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


# ---------- files ----------

def partial(sent, declared):
    """Answer 200 with fewer bytes than promised, then hang up."""
    def step(handler):
        handler.send_response(200)
        handler.send_header("Content-Length", str(declared))
        handler.end_headers()
        handler.wfile.write(b"x" * sent)
        handler.wfile.flush()
        handler.drop()
    return step


def no_length(handler):
    handler.send_response(200)
    handler.end_headers()
    handler.wfile.write(b"some bytes")


def test_a_cut_off_download_is_never_accepted(store, storage, tmp_path):
    target = tmp_path / "restored"
    storage.objects["db"] = bytes(range(250)) * 4
    storage.script = [partial(300, 1000)]
    assert store.download_file("db", str(target)) is True
    assert target.read_bytes() == storage.objects["db"]

    storage.script = [partial(300, 1000)] * 5
    with pytest.raises(S3Error):
        store.download_file("db", str(tmp_path / "other"))
    assert not (tmp_path / "other").exists()
    storage.script = [partial(3, 10)] * 5
    with pytest.raises(S3Error):
        store.get_bytes("db")


def test_a_download_without_a_length_is_refused(store, storage, tmp_path):
    storage.script = [no_length]
    with pytest.raises(S3Error, match="NoContentLength"):
        store.download_file("db", str(tmp_path / "restored"))
    assert not (tmp_path / "restored").exists()


def test_a_damaged_download_is_refused(store, storage, tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"good data")
    store.upload_file(str(source), "db")
    storage.objects["db"] = b"evil data"
    with pytest.raises(S3Error, match="Damaged"):
        store.download_file("db", str(tmp_path / "restored"))
    assert not (tmp_path / "restored").exists()


def test_a_backup_without_the_hash_still_restores(store, storage, tmp_path):
    storage.objects["db"] = b"written by boto3"
    assert store.download_file("db", str(tmp_path / "restored")) is True
    assert (tmp_path / "restored").read_bytes() == b"written by boto3"


def test_a_missing_object_returns_false_and_leaves_no_file(store, tmp_path):
    assert store.download_file("db", str(tmp_path / "restored")) is False
    assert not (tmp_path / "restored").exists()


@pytest.mark.parametrize("size", [5_000_000, 1500])  # the second fits in the write buffer
def test_a_full_disk_is_not_taken_for_a_network_fault(storage, tmp_path, size):
    storage.objects["db"] = b"x" * size
    code = """
import os, resource, sys
from backend.s3_store import S3Store
store = S3Store(bucket="b", endpoint=sys.argv[1], key_id="k", secret="s", region="r")
resource.setrlimit(resource.RLIMIT_FSIZE, (1000, 1000))
try:
    store.download_file("db", sys.argv[2])
except OSError as exc:
    print(type(exc).__name__, exc.errno, os.path.exists(sys.argv[2]))
"""
    run = subprocess.run([sys.executable, "-c", code, storage.endpoint, str(tmp_path / "new")],
                         capture_output=True, text=True)
    assert run.stdout.split() == ["OSError", "27", "False"], run.stderr
    assert len(storage.requests) == 1


@pytest.mark.parametrize("data", [b"", b"x" * 3_000_001])
def test_an_upload_says_what_it_sends(store, storage, tmp_path, data):
    import base64
    import hashlib

    source = tmp_path / "source"
    source.write_bytes(data)
    store.upload_file(str(source), "db")
    [request] = storage.requests
    headers = {name.lower(): value for name, value in request["headers"].items()}
    sha = hashlib.sha256(data).hexdigest()
    assert request["body"] == storage.objects["db"] == data
    assert headers["content-length"] == str(len(data)) and "transfer-encoding" not in headers
    assert headers["x-amz-content-sha256"] == headers["x-amz-meta-sha256"] == sha
    assert headers["content-md5"] == base64.b64encode(hashlib.md5(data).digest()).decode()


def test_a_retried_upload_sends_the_whole_file_again(store, storage, tmp_path):
    def half(handler):
        handler.rfile.read(1_000_000)
        handler.drop()

    source = tmp_path / "source"
    source.write_bytes(bytes(range(250)) * 8000)
    storage.script = [half, (503, "SlowDown")]
    store.upload_file(str(source), "db")
    assert storage.objects["db"] == source.read_bytes() and len(storage.requests) == 3


def hang_up_early(status, code):
    """Answer without reading the body, so sending it breaks."""
    def step(handler):
        handler.rfile.read(20_000)
        handler.answer(status, f"<Error><Code>{code}</Code></Error>".encode())
        handler.wfile.flush()
        time.sleep(0.2)
        handler.drop()
    return step


@pytest.fixture
def big(tmp_path):
    path = tmp_path / "big"
    with path.open("wb") as file:
        file.truncate(50_000_000)
    return str(path)


def test_a_refusal_during_an_upload_is_told_apart_from_a_lost_line(store, storage, big):
    storage.script = [hang_up_early(403, "AccessDenied")]
    with pytest.raises(S3Error, match="403 AccessDenied"):
        store.upload_file(big, "db")
    assert len(storage.requests) == 1


def test_a_yes_before_the_whole_file_is_sent_is_not_believed(store, storage, big):
    storage.script = [hang_up_early(200, "")]
    store.upload_file(big, "db")
    assert len(storage.requests) == 2 and len(storage.objects["db"]) == 50_000_000


@pytest.mark.parametrize("endpoint, host", [
    ("https://s3.example.com:443", "s3.example.com"), ("http://s3.example.com:80", "s3.example.com"),
    ("https://s3.example.com:80", "s3.example.com:80"), ("HTTPS://S3.Example.com", "s3.example.com")])
def test_the_host_signed_is_the_host_sent(endpoint, host, monkeypatch):
    """http.client leaves a default port out of the Host header."""
    import http.client

    sent = {}
    for kind in (http.client.HTTPConnection, http.client.HTTPSConnection):
        monkeypatch.setattr(kind, "connect", lambda self: setattr(self, "sock", Line(sent)))
    with pytest.raises(S3Error):
        S3Store(endpoint=endpoint, region="r", sleep=lambda s: None, **SECRETS).get_bytes("k")
    assert sent["host"] == host
    assert S3Store(endpoint=endpoint, region="r", **SECRETS).host == host


class Line:
    """A socket that notes the Host header and then breaks."""

    def __init__(self, sent):
        self.sent = sent

    def settimeout(self, seconds):
        pass

    def sendall(self, data):
        self.sent["host"] = data.split(b"Host: ")[1].split(b"\r\n")[0].decode()
        raise OSError

    def makefile(self, *args):
        raise OSError

    def close(self):
        pass


def test_a_large_file_is_streamed(storage, tmp_path):
    big = tmp_path / "big"
    with big.open("wb") as file:
        file.truncate(100_000_000)
    code = """
import resource, sys
from backend.s3_store import S3Store
store = S3Store(bucket="b", endpoint=sys.argv[1], key_id="k", secret="s", region="r")
store.put_bytes("warm", b"x"); store.get_bytes("warm")
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
before = peak()
store.upload_file(sys.argv[2], "big"); store.download_file("big", sys.argv[2] + ".back")
print(peak() - before)
"""
    run = subprocess.run([sys.executable, "-c", code, storage.endpoint, str(big)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert int(run.stdout) < 10_000  # KB
    assert (tmp_path / "big.back").stat().st_size == 100_000_000
