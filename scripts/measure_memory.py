"""How much memory the whole app uses in 512 MB, as on Render's free host.

    docker build -t luma-memtest:local .
    uv run python scripts/measure_memory.py             # tracing off
    uv run python scripts/measure_memory.py --tracing   # and on

Runs the image under deploy/start.sh in a throwaway container with no way out to
the internet. Gemini and Langfuse are stand-ins on this computer, so no key, quota
or account is used. It takes about 40 seconds and always removes its container and
network. Linux with Docker's systemd cgroups only.

Compare "programs' own" first. "Total" adds the file cache, which the kernel can
mostly take back, and which is charged to whichever container reads a file first: do
not run two at once, and repeat a run before trusting a difference of a few MiB.

Not measured: TLS to Gemini and Langfuse, S3 backups, web search, news and push.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import http.cookiejar
import http.server
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypdf  # noqa: E402
import websockets  # noqa: E402

from tests.rag.pdfs import make_pdf  # noqa: E402

MIB = 2 ** 20
ORIGIN = "http://localhost:8000"
USERS, TURNS_EACH = 3, 10  # a user may send 10 messages a minute


def docker(*arguments: str, check: bool = True) -> str:
    return subprocess.run(["docker", *arguments], check=check, capture_output=True,
                          text=True).stdout.strip()


def pdf(pages: int, size: int = 3_850_000) -> bytes:
    """A PDF of `pages` full pages, padded to about 4 MB."""
    text = "\n".join(f"Clause {n} says the tenant pays rent {uuid.uuid4().hex[:8]} on day {n}."
                     for n in range(45))
    writer = pypdf.PdfWriter(io.BytesIO(make_pdf(*[text] * pages)))
    writer.add_attachment("pad.bin", os.urandom(size))
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


class StandIns:
    """Gemini and Langfuse, on the address of the container's private network."""

    def __init__(self, address: str) -> None:
        self.traces = self.spans = self.replies = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *arguments):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                kind, answer = "application/json", {}
                if self.path.endswith("/otel/v1/traces"):
                    outer.traces += 1
                    outer.spans += sum(len(scope["spans"]) for resource in body["resourceSpans"]
                                       for scope in resource["scopeSpans"])
                elif "streamGenerateContent" in self.path:
                    outer.replies += 1
                    kind, answer = "text/event-stream", {
                        "candidates": [{"content": {"role": "model", "parts": [
                            {"text": "A plain answer of a few words. " * 20}]},
                            "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 40}}
                elif "countTokens" in self.path:
                    answer = {"totalTokens": 900}
                elif "mbedContent" in self.path:
                    vector = {"values": [0.1] * 768}
                    answer = {"embedding": vector, "embeddings": [vector]}
                sent = json.dumps(answer).encode()
                if kind == "text/event-stream":
                    sent = b"data: " + sent + b"\r\n\r\n"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(sent)))
                self.end_headers()
                self.wfile.write(sent)

        self._server = http.server.ThreadingHTTPServer((address, 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://{address}:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()


class Memory:
    """The container's memory, looked at 50 times a second."""

    def __init__(self, container: str) -> None:
        self._folder = Path(f"/sys/fs/cgroup/system.slice/docker-{container}.scope")
        self._peak, self.highest, self._live = [0.0, 0.0], [0.0, 0.0], True
        threading.Thread(target=self._watch, daemon=True).start()

    def now(self) -> tuple[float, float]:
        held = dict(line.split() for line in
                    (self._folder / "memory.stat").read_text().splitlines())
        total = int((self._folder / "memory.current").read_text())
        return int(held["anon"]) / MIB, total / MIB

    def _watch(self) -> None:
        while self._live:
            try:
                self._peak = [max(pair) for pair in zip(self._peak, self.now())]
            except OSError:
                pass
            time.sleep(0.02)

    def show(self, phase: str, note="") -> None:
        anon, total = self._peak
        self.highest = [max(pair) for pair in zip(self.highest, self._peak)]
        self._peak = [0.0, 0.0]
        print(f"{phase:30} total {total:4.0f} MiB   programs' own {anon:4.0f} MiB   {note}",
              flush=True)

    def kills(self) -> int:
        events = dict(line.split() for line in
                      (self._folder / "memory.events").read_text().splitlines())
        return int(events["oom_kill"])

    def stop(self) -> None:
        self._live = False


class Browser:
    """One signed-in user."""

    def __init__(self, base: str) -> None:
        self._base, self._jar = base, http.cookiejar.CookieJar()
        self._open = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self._jar)).open

    def ask(self, path: str, data: bytes | None = None,
            kind: str = "application/json") -> tuple[int, bytes]:
        headers = {"Origin": ORIGIN, **({"Content-Type": kind} if data else {})}
        try:
            with self._open(urllib.request.Request(self._base + path, data, headers),
                            timeout=150) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def sign_in(self, name: str) -> None:
        account = json.dumps({"username": name, "password": "memory-test-1"}).encode()
        for path in ("/api/register", "/api/login"):
            status, _ = self.ask(path, account)
            if status >= 300:
                raise SystemExit(f"{path} answered {status}")

    def upload(self, path: str, data: bytes, **fields: str) -> tuple[int, bytes]:
        mark = uuid.uuid4().hex
        parts = [f'--{mark}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
                 .encode() for name, value in fields.items()]
        parts.append(f'--{mark}\r\nContent-Disposition: form-data; name="file"; '
                     f'filename="{mark}.pdf"\r\nContent-Type: application/pdf\r\n\r\n'.encode())
        body = b"".join([*parts, data, f"\r\n--{mark}--\r\n".encode()])
        return self.ask(path, body, f"multipart/form-data; boundary={mark}")

    def new_chat(self) -> int:
        status, body = self.ask("/api/conversations", b"{}")
        if status >= 300:
            raise SystemExit(f"/api/conversations answered {status}")
        return json.loads(body)["conversation"]["conversation_id"]

    async def chat(self, conversation: int, turns: int) -> list[str]:
        """Send `turns` messages, one after the other; how each ended."""
        cookie = "; ".join(f"{c.name}={c.value}" for c in self._jar)
        ended = []
        async with websockets.connect(self._base.replace("http", "ws", 1) + "/ws", origin=ORIGIN,
                                      additional_headers={"Cookie": cookie}) as socket:
            for _ in range(turns):
                request = uuid.uuid4().hex
                await socket.send(json.dumps({
                    "type": "message", "content": "What is the tallest mountain?",
                    "conversation_id": conversation, "request_id": request}))
                while True:
                    event = json.loads(await asyncio.wait_for(socket.recv(), 60))
                    if event.get("request_id") == request and event["type"] in (
                            "complete", "cancelled", "error"):
                        ended.append(event["type"])
                        break
        return ended


def together(work, items) -> list:
    with concurrent.futures.ThreadPoolExecutor(len(items)) as pool:
        return list(pool.map(work, items))


def measure(base: str, memory: Memory) -> None:
    users = [Browser(base) for _ in range(USERS)]
    for _ in range(200):
        try:
            if users[0].ask("/api/health")[0] == 200:
                break
        except OSError:
            pass
        time.sleep(0.3)
    else:
        raise SystemExit("The app did not start.")
    memory.show("starting")
    time.sleep(3)
    memory.show("idle")
    for user in users:
        user.sign_in(f"memory{uuid.uuid4().hex[:8]}")
    first = users[0]
    chats = [user.new_chat() for user in users]

    async def everyone():
        return await asyncio.gather(*(user.chat(chat, TURNS_EACH)
                                      for user, chat in zip(users, chats)))

    ended = [how for each in asyncio.run(everyone()) for how in each]
    time.sleep(6)  # the sender works every 5 s
    memory.show(f"{len(ended)} chat turns, 3 at a time",
                ", ".join(f"{ended.count(how)} {how}" for how in sorted(set(ended))))

    def add(data):
        return first.upload("/api/documents", data)[0]

    status = add(pdf(50))
    time.sleep(2)
    memory.show("one 4 MB, 50-page document", status)
    statuses = together(add, [pdf(50) for _ in range(10)])
    time.sleep(2)
    memory.show("ten of them at once", statuses)

    def attach(data):
        return first.upload(f"/api/conversations/{chats[0]}/attachments", data,
                            upload_id=str(uuid.uuid4()))[0]

    statuses = together(attach, [pdf(10) for _ in range(3)])
    time.sleep(2)
    memory.show("three chat PDFs at once", statuses)


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("--tracing", action="store_true", help="send traces to a stand-in")
    options.add_argument("--image", default="luma-memtest:local")
    chosen = options.parse_args()
    name = f"luma-memtest-{uuid.uuid4().hex[:8]}"
    servers = memory = None
    docker("network", "create", "--internal", name)
    try:
        servers = StandIns(docker("network", "inspect", "-f",
                                  "{{(index .IPAM.Config 0).Gateway}}", name))
        settings = {
            "DATABASE_KEY": "test-key", "GEMINI_API_KEY": "fake", "DB_PATH": "/data/app.db",
            "GOOGLE_GEMINI_BASE_URL": servers.url, "DOCUMENTS_ENABLED": "1",
            "QDRANT_URL": ":memory:", "WEATHER_ENABLED": "1", "HEALTH_LOG_SECONDS": "60",
            "DAILY_MESSAGE_LIMIT": "0", "PORT": "8000",
            "TRACING_ENABLED": "1" if chosen.tracing else "0", "LANGFUSE_HOST": servers.url,
            "LANGFUSE_SECRET_KEY": "fake", "LANGFUSE_PROJECT_ID": "fake"}
        container = docker(
            "run", "-d", "--name", name, "--network", name, "--memory", "512m",
            "--memory-swap", "512m", *(part for key, value in settings.items()
                                       for part in ("-e", f"{key}={value}")),
            chosen.image, "./deploy/start.sh")
        address = docker("inspect", "-f",
                         f'{{{{(index .NetworkSettings.Networks "{name}").IPAddress}}}}', name)
        memory = Memory(container)
        print(f"tracing {'on' if chosen.tracing else 'off'}")
        measure(f"http://{address}:8000", memory)
        anon, total = memory.highest
        print(f"{'HIGHEST':30} total {total:4.0f} MiB   programs' own {anon:4.0f} MiB   "
              f"killed for memory: {memory.kills()}")
        print(f"Gemini calls answered: {servers.replies}; trace requests: {servers.traces}, "
              f"spans: {servers.spans}")
        lines = [line for line in docker("logs", name).splitlines() if "Health rss_mb" in line]
        print(lines[-1][lines[-1].index("Health"):] if lines else "no health line")
    except BaseException:
        print(docker("logs", "--tail", "15", name, check=False), file=sys.stderr)
        raise
    finally:
        if memory is not None:
            memory.stop()
        docker("rm", "-f", name, check=False)
        docker("network", "rm", name, check=False)
        if servers is not None:
            servers.close()


if __name__ == "__main__":
    main()
