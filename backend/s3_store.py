"""The four S3 operations the backups need, with the standard library only.

boto3 costs each service about 25 MB, and four services share one small host.
Any S3-compatible storage works (Backblaze B2, R2, MinIO, AWS), addressed as
<endpoint>/<bucket>/<key> and signed with AWS Signature Version 4.

These backups may be the only copy of the data, so an answer is never guessed:
an object is missing only if the storage says NoSuchKey, and anything else that
is not a plain success raises S3Error.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import os
import random
import re
import ssl
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, urlsplit

ATTEMPTS = 5
MAX_WAIT_SECONDS = 20
CONNECT_TIMEOUT_SECONDS = 10
READ_TIMEOUT_SECONDS = 60
_PIECE = 1024 * 1024
_HASH_HEADER = "x-amz-meta-sha256"
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_RETRY_CODES = {"RequestTimeout", "SlowDown"}
_CODE = re.compile(rb"<Code>\s*([A-Za-z0-9.]{1,80})\s*</Code>")
_B2_HOST = re.compile(r"s3\.([a-z0-9-]+)\.backblazeb2\.com")


class S3Error(RuntimeError):
    """A failed request: its method, status and code. Never a name or a key."""

    def __init__(self, method: str, status: int | None, code: str):
        super().__init__(f"S3 {method} failed: " + " ".join(
            str(part) for part in (status, code) if part))
        self.status, self.code = status, code


class _Passing(Exception):
    """A fault worth another attempt."""

    def __init__(self, error: S3Error, wait: float | None = None):
        super().__init__()
        self.error, self.wait = error, wait


class _DiskError(Exception):
    """This host's disk failed, not the storage: an OSError that is not retried."""

    def __init__(self, error: OSError):
        super().__init__()
        self.error = error


def _to_disk(action: Callable, *args) -> None:
    try:
        action(*args)
    except OSError as exc:
        raise _DiskError(exc) from None


def object_path(bucket: str, key: str) -> str:
    """The path as it is both signed and sent."""
    return quote(f"/{bucket}/{key}", safe="/-_.~")


def sign(method: str, host: str, path: str, headers: dict[str, str], payload_sha256: str, *,
         key_id: str, secret: str, region: str, now: datetime) -> dict[str, str]:
    """`headers` with the signature added (AWS Signature Version 4)."""
    moment = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    signed = headers | {"x-amz-content-sha256": payload_sha256, "x-amz-date": moment}
    lines = sorted((name.lower(), value.strip()) for name, value in (signed | {"host": host}).items())
    names = ";".join(name for name, _ in lines)
    request = "\n".join([method, path, "", *(f"{name}:{value}" for name, value in lines), "",
                         names, payload_sha256])
    scope = f"{moment[:8]}/{region}/s3/aws4_request"
    text = "\n".join(["AWS4-HMAC-SHA256", moment, scope,
                      hashlib.sha256(request.encode()).hexdigest()])
    key = f"AWS4{secret}".encode()
    for part in (*scope.split("/"), text):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    return signed | {"Authorization": f"AWS4-HMAC-SHA256 Credential={key_id}/{scope}, "
                                      f"SignedHeaders={names}, Signature={key.hex()}"}


class S3Store:
    def __init__(self, *, bucket: str, endpoint: str | None, key_id: str, secret: str,
                 region: str | None, sleep: Callable[[float], None] = time.sleep):
        url = urlsplit(endpoint or f"https://s3.{region or 'us-east-1'}.amazonaws.com")
        if url.scheme not in ("http", "https") or not url.netloc or url.path.strip("/"):
            raise ValueError("BACKUP_S3_ENDPOINT must be like https://s3.region.example.com.")
        # http.client leaves the default port out of the Host header, which is signed.
        self.host = url.netloc.lower().removesuffix(":443" if url.scheme == "https" else ":80")
        b2 = _B2_HOST.fullmatch(self.host)
        self.region = region or (b2[1] if b2 else "us-east-1")
        self._bucket, self._key_id, self._secret = bucket, key_id, secret
        self._tls = ssl.create_default_context() if url.scheme == "https" else None
        self.sleep = sleep  # DatabaseBackup replaces it, so that stopping cuts a wait short

    def get_bytes(self, key: str) -> bytes | None:
        return self._request("GET", key, _whole_body)

    def put_bytes(self, key: str, data: bytes) -> None:
        self._request("PUT", key, _nothing, body=data, sha256=hashlib.sha256(data).hexdigest(),
                      headers={"Content-Length": str(len(data))})

    def download_file(self, key: str, path: str) -> bool:
        """False if there is no such object. A file is left at `path` only if
        every byte arrived."""
        def save(response) -> bool:
            if response.length is None:
                raise S3Error("GET", response.status, "NoContentLength")
            expected, sha256 = response.length, hashlib.sha256()
            while piece := response.read(_PIECE):
                sha256.update(piece)
                _to_disk(file.write, piece)
                expected -= len(piece)
            _to_disk(file.flush)
            # http.client says nothing when a body read in pieces is cut off.
            if expected:
                raise _Passing(S3Error("GET", response.status, "CutOff"))
            # Backups made by boto3 carry no hash.
            if response.getheader(_HASH_HEADER) not in (None, sha256.hexdigest()):
                raise _Passing(S3Error("GET", response.status, "Damaged"))
            return True

        def start_again(response) -> bool:
            _to_disk(file.seek, 0)
            _to_disk(file.truncate)
            return save(response)

        found = False
        try:
            with open(path, "wb") as file:
                found = bool(self._request("GET", key, start_again))
        except _DiskError as exc:
            raise exc.error from None
        finally:
            if not found and os.path.exists(path):
                os.unlink(path)
        return found

    def upload_file(self, path: str, key: str) -> None:
        """One PUT: the storage replaces the old object only once it has it all."""
        sha256, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
        with open(path, "rb") as file:
            size = 0
            while piece := file.read(_PIECE):
                sha256.update(piece)
                md5.update(piece)
                size += len(piece)
            self._request("PUT", key, _nothing, body=file, sha256=sha256.hexdigest(), headers={
                "Content-Length": str(size), _HASH_HEADER: sha256.hexdigest(),
                "Content-MD5": base64.b64encode(md5.digest()).decode()})

    # ---------- requests ----------
    def _request(self, method: str, key: str, receive: Callable[[Any], Any], *, body=None,
                 sha256: str = hashlib.sha256(b"").hexdigest(),
                 headers: dict[str, str] | None = None) -> Any:
        """What `receive` makes of a 200 answer; None if a GET finds no such key."""
        path = object_path(self._bucket, key)
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return self._attempt(method, path, receive, body, sha256, headers or {})
            except _Passing as fault:
                if attempt == ATTEMPTS:
                    raise fault.error from None
                wait = fault.wait
                if wait is None:
                    wait = random.random() * 2 ** (attempt - 1)
                self.sleep(min(MAX_WAIT_SECONDS, wait))

    def _attempt(self, method, path, receive, body, sha256, headers) -> Any:
        # Signed again each time: a signature is good for a few minutes only.
        signed = sign(method, self.host, path, headers, sha256, key_id=self._key_id,
                      secret=self._secret, region=self.region, now=datetime.now(timezone.utc))
        connection = (
            http.client.HTTPSConnection(self.host, timeout=CONNECT_TIMEOUT_SECONDS,
                                        context=self._tls)
            if self._tls else
            http.client.HTTPConnection(self.host, timeout=CONNECT_TIMEOUT_SECONDS))
        try:
            connection.connect()
            connection.sock.settimeout(READ_TIMEOUT_SECONDS)
            response = _exchange(connection, method, path, body, signed)
            if response.status == 200:
                return receive(response)
            found = _CODE.search(response.read(64 * 1024))
            code = found[1].decode() if found else ""
            if method == "GET" and response.status == 404 and code == "NoSuchKey":
                return None
            error = S3Error(method, response.status, code)
            if response.status in _RETRY_STATUSES or code in _RETRY_CODES:
                raise _Passing(error, _retry_after(response))
            raise error
        except (OSError, http.client.HTTPException) as exc:
            raise _Passing(S3Error(method, None, type(exc).__name__)) from None
        finally:
            connection.close()


def _exchange(connection, method, path, body, headers):
    if hasattr(body, "seek"):
        body.seek(0)  # an earlier attempt may have sent part of it
    try:
        connection.request(method, path, body=body, headers=headers)
    except OSError:
        # The storage may refuse and hang up before the whole body is sent: its
        # answer says more than the broken line.
        try:
            response = connection.getresponse()
        except (OSError, http.client.HTTPException):
            response = None
        if response is None or response.status == 200:  # 200 without the whole body: no
            raise
        return response
    return connection.getresponse()


def _retry_after(response) -> float | None:
    value = response.getheader("Retry-After") or ""
    return float(value) if value.isdecimal() else None


def _whole_body(response) -> bytes:
    if response.length is None:
        raise S3Error("GET", response.status, "NoContentLength")
    return response.read()  # raises IncompleteRead if it is cut off


def _nothing(response) -> None:
    response.read()
