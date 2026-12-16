"""The LLM library's data port in the test process (plan 2b): notes,
memories and tasks in an in-process records service (the web app's
RemoteData over InProcessStub), the rest in chat's own tables, as chat's
CallData serves them. Also helpers that seed and read records for tests."""

from backend.chat import data_rpc, db
from backend.llm import ports
from backend.orchestrator.grpc_session import Identity
from backend.orchestrator.llm_ports import RemoteData
from tests.records_inprocess import InProcessStub

_stub = InProcessStub()


def _timezone(user_id: int) -> str:
    try:
        return db.get_user_timezone(user_id)
    except Exception:
        return "UTC"


def remote(user_id: int) -> RemoteData:
    return RemoteData(None, Identity(int(user_id), _timezone(user_id)), records=_stub)


class LocalData:
    def __getattr__(self, method: str):
        if method in data_rpc.METHODS:
            return lambda user_id, *a, **k: getattr(data_rpc._adapter, method)(user_id, *a, **k)
        if method.startswith("_") or not hasattr(ports.ChatData, method):
            raise AttributeError(method)
        return lambda user_id, *a, **k: getattr(remote(user_id), method)(user_id, *a, **k)


# ---- Seeding and reading (tests) ---------------------------------------------
_keys = iter(range(1, 10**9))


def _key() -> str:
    return f"test-seed:{next(_keys)}"


def save_note(user_id: int, title: str, content: str) -> int:
    return remote(user_id).save_note_idempotent(user_id, title, content, _key())["id"]


def save_memory(user_id: int, title: str, content: str) -> int:
    return remote(user_id).save_memory_idempotent(user_id, title, content, _key())["id"]


def create_task(user_id: int, title: str, due_at_local: str = "") -> int:
    return remote(user_id).create_task_idempotent(user_id, title, due_at_local,
                                                  _key())["id"]


def complete_task(user_id: int, task_id: int) -> dict:
    return remote(user_id).complete_task_idempotent(user_id, task_id, _key())


def get_tasks(user_id: int) -> list[dict]:
    return remote(user_id).get_tasks(user_id)


def search_notes(user_id: int, keyword: str = "") -> list[dict]:
    return remote(user_id).search_notes(user_id, keyword)


def search_memories(user_id: int, keyword: str = "") -> list[dict]:
    return remote(user_id).search_memories(user_id, keyword)


def list_memories(user_id: int, limit: int = 20, offset: int = 0):
    return remote(user_id).list_memories(user_id, limit, offset)


# Direct writes in records (as the sidebar makes them), same database.
def _items():
    from backend.records import items

    return items


def _tasks():
    from backend.records import tasks

    return tasks


def list_notes(user_id: int) -> list[dict]:
    return _items().list_page("note", user_id, 100, 0)[0]


def delete_note(user_id: int, note_id: int) -> bool:
    return _items().delete("note", user_id, note_id, _key())["success"]


def delete_memory(user_id: int, memory_id: int) -> bool:
    return _items().delete("memory", user_id, memory_id, _key())["success"]


def update_note(user_id: int, note_id: int, title: str, content: str) -> dict:
    return _items().update("note", user_id, note_id, title, content, _key())


def delete_task(user_id: int, task_id: int) -> bool:
    return _tasks().delete(user_id, task_id, _key())["success"]


def edit_task(user_id: int, task_id: int, title, due_at_local, timezone: str = "") -> dict:
    return _tasks().edit(user_id, task_id, title, due_at_local, timezone or _timezone(user_id),
                         _key())


def stored_answers(user_id: int | None = None) -> list[dict]:
    """Records' retry rows for item and task writes (api_idempotency)."""
    from backend.records import store

    conn = store.get_connection()
    try:
        rows = conn.execute("SELECT * FROM api_idempotency").fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows if user_id is None or row["user_id"] == user_id]


class _Patched(LocalData):
    def __init__(self, overrides: dict):
        self._overrides = overrides

    def __getattr__(self, method: str):
        if method != "_overrides" and method in self._overrides:
            fake = self._overrides[method]

            def call(*args, **kwargs):
                if kwargs.get("expected", 0) is None:  # the old call shape
                    kwargs.pop("expected")
                return fake(*args, **kwargs)
            return call
        return super().__getattr__(method)


def patch_port(monkeypatch, method: str, fake) -> None:
    """Replace one method of the library's default data port for a test."""
    current = ports._default if hasattr(ports, "_default") else None
    overrides = dict(current._overrides) if isinstance(current, _Patched) else {}
    overrides[method] = fake
    monkeypatch.setattr(ports, "_default", _Patched(overrides))
