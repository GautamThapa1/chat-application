"""A local stand-in for Langfuse: keeps what it is sent, may be slow or refuse."""

import contextlib
import http.server
import json
import threading
import time


class Langfuse:
    def __init__(self):
        self.requests: list[dict] = []
        self.answers: list[tuple[int, dict]] = []  # (status, headers), used up first
        self.delay = 0.0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.requests.append({"path": self.path, "body": body, "headers": {
                    name.lower(): value for name, value in self.headers.items()}})
                time.sleep(outer.delay)
                status, headers = outer.answers.pop(0) if outer.answers else (200, {})
                with contextlib.suppress(OSError):  # the sender gave up
                    self.send_response(status)
                    for name, value in headers.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self.host = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    def sent(self, path: str) -> list[dict]:
        return [r for r in list(self.requests) if r["path"] == path]

    def spans(self) -> list[dict]:
        """Every span received, its attributes as a plain dict."""
        found = []
        for request in self.sent("/api/public/otel/v1/traces"):
            for resource in json.loads(request["body"])["resourceSpans"]:
                for scope in resource["scopeSpans"]:
                    for span in scope["spans"]:
                        found.append({**span, "attributes": {
                            a["key"]: next(iter(a["value"].values()))
                            for a in span["attributes"]}})
        return found

    def scores(self) -> list[dict]:
        return [score for request in self.sent("/api/public/scores")
                for score in json.loads(request["body"])]
