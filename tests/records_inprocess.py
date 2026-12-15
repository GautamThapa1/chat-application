"""Records in the test process: chat's real RecordsClient talks to the real
RecordsServicer through a stub that calls it directly (no sockets)."""

import asyncio
import threading

import grpc

from backend import internal_auth
from backend.records import server, store


class _Abort(grpc.RpcError):
    def __init__(self, code, details):
        super().__init__(details)
        self._code, self._details = code, details

    def code(self):
        return self._code

    def details(self):
        return self._details


class _Context:
    async def abort(self, code, details=""):
        raise _Abort(code, details)


class InProcessStub:
    """Each call runs the servicer method in a fresh thread and event loop,
    as the identity its metadata names."""

    def __init__(self):
        self._servicer = server.RecordsServicer()
        self._ready: set[str] = set()

    def __getattr__(self, name):
        method = getattr(self._servicer, name)

        def call(request, metadata=(), timeout=None):
            meta = dict(metadata)
            if store.DB_PATH not in self._ready:
                store.init_db()
                self._ready.add(store.DB_PATH)

            async def run():
                internal_auth._current_user.set(
                    int(meta["x-user-id"]) if "x-user-id" in meta else None)
                internal_auth._current_timezone.set(meta.get("x-user-tz", "UTC"))
                result = method(request, _Context())
                if hasattr(result, "__aiter__"):
                    return [item async for item in result]
                return await result

            box = {}

            def worker():
                try:
                    box["value"] = asyncio.run(run())
                except BaseException as exc:  # handed back to the caller
                    box["error"] = exc

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
            if "error" in box:
                raise box["error"]
            return box["value"]

        return call


class InProcessAioStub:
    """The same, awaitable: for the web app's async records calls."""

    def __init__(self, sync: InProcessStub | None = None):
        self._sync = sync or InProcessStub()

    def __getattr__(self, name):
        call = getattr(self._sync, name)

        async def acall(request, metadata=(), timeout=None):
            return await asyncio.to_thread(call, request, metadata=metadata, timeout=timeout)

        return acall


def records_stubs() -> dict:
    """TurnRunner's records keywords, served in process (the test's records file)."""
    sync = InProcessStub()
    return {"records_sync": sync, "records_aio": InProcessAioStub(sync)}


# What a test turn wrote to records (the in-process file), for assertions.
def _ready() -> None:
    store.init_db()


def notes(user_id: int, keyword: str = "") -> list[dict]:
    from backend.records import items

    _ready()
    return items.search("note", user_id, keyword)


def save_note(user_id: int, title: str, content: str) -> int:
    import uuid

    from backend.records import items

    _ready()
    return items.save("note", user_id, title, content, uuid.uuid4().hex)["id"]


def tasks(user_id: int) -> list[dict]:
    from backend.records import tasks as record_tasks

    _ready()
    return record_tasks.list_all(user_id)
