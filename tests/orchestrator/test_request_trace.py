"""Every HTTP request gets a trace id: in the response header, in the web
app's log lines and in the metadata of the service calls it makes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from backend.generated import auth_pb2, records_pb2
from backend.orchestrator import main


def client():
    calls = []

    def recording(response):
        async def call(request, metadata=(), **_):
            calls.append(dict(metadata))
            return response
        return call

    main.app.state.grpc_stub = SimpleNamespace(ForgetUnparked=recording(SimpleNamespace()))
    main.app.state.records_stub = SimpleNamespace(
        ListItems=recording(records_pb2.ItemPage(items_json="[]", total_count=0)),
    )
    main.app.state.auth_stub = SimpleNamespace(
        AuthenticateSession=recording(auth_pb2.AuthenticatedUser(user_id=1, timezone="UTC")),
        Login=recording(auth_pb2.LoginResponse(user_id=1, session_token="t")),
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


def test_each_api_request_is_one_line_with_its_route_template(caplog):
    import logging
    api, _ = client()
    api.cookies.set("session", "tok")
    main.app.state.records_stub.DeleteItem = AsyncMock(return_value=SimpleNamespace(success=True))
    with caplog.at_level(logging.INFO, logger="backend.orchestrator.request_log"):
        api.get("/api/notes?limit=5")
        api.delete("/api/notes/42")
        api.get("/api/health")
    lines = [r for r in caplog.records if r.name == "backend.orchestrator.request_log"]
    assert [r.getMessage().rsplit(" ", 1)[0] for r in lines] == [
        "HTTP GET /api/notes 200", "HTTP DELETE /api/notes/{note_id} 200"]
    assert all(r.getMessage().endswith("ms") for r in lines)
    assert lines[1].http["route"] == "/api/notes/{note_id}" and "42" not in lines[1].getMessage()


def test_no_user_text_reaches_the_web_apps_logs(caplog):
    import logging
    import grpc
    from tests.orchestrator.fake_auth import rpc_error
    marker = "zebra-umbrella-7731"
    api, _ = client()
    api.cookies.set("session", "tok")
    main.app.state.records_stub.UpdateItem = AsyncMock(side_effect=rpc_error(
        grpc.StatusCode.INTERNAL, f"Unexpected error saving {marker}"))
    with caplog.at_level(logging.DEBUG):
        assert api.put(f"/api/notes/7?q={marker}",
                       json={"title": f"T {marker}", "content": f"C {marker}"}).status_code == 503
    app_lines = [r.getMessage() for r in caplog.records if r.name.startswith("backend")]
    assert "HTTP PUT /api/notes/{note_id} 503" in " ".join(app_lines)
    assert not any(marker in line for line in app_lines)


def test_pages_and_static_files_are_not_logged(caplog):
    # Called directly: "/" is served from frontend/dist, which CI builds only
    # after the backend tests, so a real request would fail there.
    import logging
    import time
    from backend.orchestrator import request_log
    with caplog.at_level(logging.DEBUG, logger="backend.orchestrator.request_log"):
        for path in ("/", "/assets/index-abc.js", "/favicon.ico", "/api/health"):
            request = SimpleNamespace(url=SimpleNamespace(path=path), method="GET", scope={})
            request_log._log_request(request, 200, time.perf_counter())
    assert caplog.records == []


def test_no_user_text_reaches_the_logs_when_stop_is_claimed(caplog):
    """Stop's ClaimStop path (claim, its failure, cancel, the stopped save)."""
    import asyncio
    import json
    import logging

    from tests.orchestrator import test_websocket as ws

    marker = "zebra-umbrella-7731"

    async def stop(claim_error):
        stub = ws.endless_stream(ws.started(), ws.chunk(f"partial {marker}", 0))
        stub.claim_error = claim_error
        websocket = ws.LiveWebSocket()
        task = ws.start_endpoint(websocket, stub)
        websocket.push(json.loads(ws.create_message(f"Hello {marker}")))
        await websocket.next_event("chunk")
        websocket.push({"type": "cancel", "request_id": "request-1"})
        await websocket.next_event("cancelled")
        websocket.disconnect()
        await asyncio.wait_for(task, timeout=1)
        return stub

    with caplog.at_level(logging.DEBUG):
        claimed = asyncio.run(stop(None))
        failed = asyncio.run(stop(RuntimeError(f"claim failed {marker}")))
    assert claimed.claims and failed.claims, "both stops really claimed"
    assert "RuntimeError" in caplog.text, "the failed claim was logged by its type"
    assert not any(marker in r.getMessage() for r in caplog.records)


def test_api_answers_are_never_cached_by_the_browser():
    """Seen live: a tab reopened with Ctrl+Shift+T replayed a cached 401 from
    /api/me without asking the server, and showed the login form."""
    api, _ = client()
    for path in ("/api/me", "/api/health"):
        assert api.get(path).headers.get("cache-control") == "no-store", path
