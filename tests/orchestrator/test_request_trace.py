"""Every HTTP request gets a trace id: in the response header, in the web
app's log lines and in the metadata of the service calls it makes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from backend.generated import chat_pb2
from backend.orchestrator import main


def client():
    calls = []

    def recording(response):
        async def call(request, metadata=(), **_):
            calls.append(dict(metadata))
            return response
        return call

    main.app.state.grpc_stub = SimpleNamespace(
        ListNotes=recording(chat_pb2.ListNotesResponse(total_count=0)),
        Login=recording(chat_pb2.LoginResponse(user_id=1, session_token="t")),
    )
    return TestClient(main.app), calls


def test_a_request_gets_a_trace_id_that_reaches_the_service():
    api, calls = client()
    api.cookies.set("session", "tok")
    response = api.get("/api/notes")
    trace = response.headers["X-Trace-Id"]
    assert len(trace) == 12
    assert calls[-1]["x-trace-id"] == trace
    assert api.get("/api/notes").headers["X-Trace-Id"] != trace, "one per request"


def test_a_well_formed_incoming_trace_id_is_kept_and_anything_else_replaced():
    api, calls = client()
    api.cookies.set("session", "tok")
    assert api.get("/api/notes", headers={"X-Trace-Id": "support-ab12"}).headers["X-Trace-Id"] == "support-ab12"
    for bad in ("has space", "x" * 65, "new\\nline", ""):
        got = api.get("/api/notes", headers={"X-Trace-Id": bad}).headers["X-Trace-Id"]
        assert got != bad and len(got) == 12


def test_login_carries_the_trace_id_to_the_service_too():
    api, calls = client()
    response = api.post("/api/login", json={"username": "someone", "password": "long-enough-1"})
    assert calls[-1]["x-trace-id"] == response.headers["X-Trace-Id"]


def test_the_browser_may_read_the_trace_id_across_origins():
    cors = next(m for m in main.app.user_middleware if m.cls.__name__ == "CORSMiddleware")
    assert "X-Trace-Id" in cors.kwargs["expose_headers"]
