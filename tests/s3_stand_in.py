"""A local stand-in for S3 storage: keeps objects, records requests, and gives
scripted answers first (a status with a code, a cut-off body, a dropped line)."""

from __future__ import annotations

import base64
import hashlib
import http.server
import threading
from urllib.parse import parse_qs, unquote


class Storage:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.meta: dict[str, dict[str, str]] = {}
        self.requests: list[dict] = []
        self.versions: dict[str, list[str]] = {}  # B2 keeps old ones on a delete by name
        self._parts: dict[str, dict[int, bytes]] = {}  # boto3 splits files over 8 MB
        self.script: list = []  # callables (handler) or (status, code[, headers])
        storage = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def answer(self, status, body=b"", headers=None):
                self.send_response(status)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def drop(self):
                self.close_connection = True
                self.connection.shutdown(2)

            def _serve(self):
                step = storage.script.pop(0) if storage.script else None
                seen = {"method": self.command, "path": self.path, "headers": dict(self.headers)}
                storage.requests.append(seen)
                if callable(step):
                    self.close_connection = True
                    return step(self)
                body = self._body()
                seen["body"] = body
                if step:
                    status, code, *rest = step
                    xml = f"<Error><Code>{code}</Code></Error>".encode() if code else b""
                    return self.answer(status, xml, rest[0] if rest else None)
                path, _, query = self.path.partition("?")
                key = (unquote(path).split("/", 2) + [""])[2]
                query = parse_qs(query, keep_blank_values=True)
                if "versions" in query:
                    prefix = query.get("prefix", [""])[0]
                    return self.answer(200, b"<ListVersionsResult><IsTruncated>false</IsTruncated>" + "".join(
                        f"<Version><Key>{name}</Key><VersionId>{version}</VersionId></Version>"
                        for name, found in storage.versions.items() if name.startswith(prefix)
                        for version in found).encode() + b"</ListVersionsResult>")
                if self.command == "POST" and "uploads" in query:
                    storage._parts[key] = {}
                    return self.answer(200, b"<InitiateMultipartUploadResult><UploadId>1</UploadId>"
                                            b"</InitiateMultipartUploadResult>")
                if self.command == "POST":
                    parts = storage._parts.pop(key)
                    storage.objects[key] = b"".join(parts[n] for n in sorted(parts))
                    storage.meta.pop(key, None)
                    storage.add_version(key)
                    return self.answer(200, b"<CompleteMultipartUploadResult><ETag>x</ETag>"
                                            b"</CompleteMultipartUploadResult>")
                if "partNumber" in query:
                    storage._parts[key][int(query["partNumber"][0])] = body
                    return self.answer(200, headers={"ETag": '"x"'})
                if self.command == "GET":
                    if key not in storage.objects:
                        return self.answer(404, b"<Error><Code>NoSuchKey</Code></Error>")
                    return self.answer(200, storage.objects[key], {
                        "ETag": f'"{hashlib.md5(storage.objects[key]).hexdigest()}"',
                        **storage.meta.get(key, {})})
                if self.command == "DELETE":
                    version = query.get("versionId", [""])[0]
                    if version in storage.versions.get(key, []):
                        storage.versions[key].remove(version)
                    if not version or not storage.versions.get(key):
                        storage.objects.pop(key, None)
                    return self.answer(204)
                md5 = self.headers.get("Content-MD5")
                if md5 and md5 != base64.b64encode(hashlib.md5(body).digest()).decode():
                    return self.answer(400, b"<Error><Code>BadDigest</Code></Error>")
                storage.objects[key] = body
                storage.add_version(key)
                storage.meta[key] = {n: v for n, v in self.headers.items()
                                     if n.lower().startswith("x-amz-meta-")}
                self.answer(200, headers={"ETag": f'"{hashlib.md5(body).hexdigest()}"'})

            def _body(self):
                if self.headers.get("Expect", "").lower() == "100-continue":
                    pass  # http.server has already answered it
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            do_GET = do_PUT = do_POST = do_DELETE = _serve

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.endpoint = f"http://127.0.0.1:{self._server.server_port}"

    def add_version(self, key):
        found = self.versions.setdefault(key, [])
        found.append(f"v{len(found)}")

    def close(self):
        self._server.shutdown()
        self._server.server_close()
