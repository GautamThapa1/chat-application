"""The shared logging setup: one format for every line, uvicorn's included."""

import io
import logging

import pytest

from shared_common.common import log


@pytest.fixture
def captured(monkeypatch):
    """setup_logging, with its handler writing into a buffer."""
    buffer = io.StringIO()
    monkeypatch.setattr(log.sys, "stdout", buffer)
    log.setup_logging("test-service")
    yield buffer
    logging.getLogger().handlers.clear()


def test_uvicorn_lines_use_our_format_and_its_access_log_is_off(captured):
    logging.getLogger("uvicorn.error").info("Started server process [1]")
    logging.getLogger("uvicorn.access").info('1.2.3.4:5 - "GET / HTTP/1.1" 200')
    lines = captured.getvalue().splitlines()
    assert len(lines) == 1, lines
    assert "[test-service]" in lines[0] and "Started server process" in lines[0]


def test_uvicorn_connection_lines_with_client_addresses_are_dropped(captured):
    error = logging.getLogger("uvicorn.error")
    error.info('%s - "WebSocket %s" [accepted]', "1.2.3.4:5", "/ws")
    error.info("connection open")
    error.info("connection closed")
    error.warning("Invalid HTTP request received.")
    assert [line.split(": ", 1)[1] for line in captured.getvalue().splitlines()] == [
        "Invalid HTTP request received."]


def test_text_lines_start_with_a_full_12_hour_time(captured):
    import re
    with log.trace_context("abc123"):
        logging.getLogger("backend.x").info("hello")
    line = captured.getvalue().strip()
    assert re.match(r"\d{4}-\d{2}-\d{2} (0[1-9]|1[0-2]):\d{2}:\d{2}\.\d{3} [AP]M UTC INFO    \[test-service\] \[abc123\] backend\.x: hello$", line), line


def test_json_lines_carry_the_fields_and_extras(monkeypatch):
    import json
    buffer = io.StringIO()
    monkeypatch.setattr(log.sys, "stdout", buffer)
    monkeypatch.setenv("LOG_FORMAT", "json")
    log.setup_logging("test-service")
    try:
        with log.trace_context("t-1"):
            logging.getLogger("backend.y").warning("Turn %s", "error", extra={"turn": {"ms": 5}})
            try:
                raise ValueError("bad")
            except ValueError:
                logging.getLogger("backend.y").exception("RPC SaveNote failed")
    finally:
        logging.getLogger().handlers.clear()
    first, second = (json.loads(line) for line in buffer.getvalue().splitlines())
    assert first["level"] == "WARNING" and first["service"] == "test-service"
    assert first["trace"] == "t-1" and first["logger"] == "backend.y"
    assert first["message"] == "Turn error" and first["turn"] == {"ms": 5}
    assert first["time"].endswith("Z")
    assert second["message"] == "RPC SaveNote failed" and "ValueError: bad" in second["exception"]


def test_the_service_startup_line_names_settings_but_never_secrets(monkeypatch):
    from backend.chat import main as service_main
    secrets = {"GEMINI_API_KEY": "AIza-secret-1", "DATABASE_KEY": "db-secret-2",
               "TAVILY_API_KEY": "tvly-secret-3", "VAPID_PRIVATE_KEY": "vapid-secret-4",
               "BACKUP_S3_SECRET": "s3-secret-5"}
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("BACKUP_S3_BUCKET", "bucket")

    line = service_main.startup_summary()

    assert "backup=on" in line and "embeddings=" in line
    # Model, web search and push settings belong to the web app now (plan 3).
    assert "model=" not in line and "web_search" not in line and "push" not in line
    assert not any(value in line for value in secrets.values())


def test_log_times_can_be_in_nepal_time(monkeypatch):
    import re
    buffer = io.StringIO()
    monkeypatch.setattr(log.sys, "stdout", buffer)
    monkeypatch.setenv("LOG_TIMEZONE", "Asia/Kathmandu")
    log.setup_logging("test-service")
    try:
        record = logging.LogRecord("backend.x", logging.INFO, __file__, 1, "hello", None, None)
        record.created = 1765263600.5  # 2025-12-09T07:00:00.500Z
        logging.getLogger().handlers[0].handle(record)
    finally:
        logging.getLogger().handlers.clear()
    assert buffer.getvalue().startswith("2025-12-09 12:45:00.500 PM +05:45 INFO")


def test_an_unknown_timezone_falls_back_to_utc(monkeypatch):
    buffer = io.StringIO()
    monkeypatch.setattr(log.sys, "stdout", buffer)
    monkeypatch.setenv("LOG_TIMEZONE", "Mars/Olympus")
    log.setup_logging("test-service")
    try:
        logging.getLogger("backend.x").info("hello")
    finally:
        logging.getLogger().handlers.clear()
    assert "Unknown LOG_TIMEZONE 'Mars/Olympus'; logging in UTC." in buffer.getvalue()
    assert " AM UTC " in buffer.getvalue().splitlines()[-1] or " PM UTC " in buffer.getvalue().splitlines()[-1]


def test_morning_and_midnight_read_as_12_hour_times(monkeypatch):
    buffer = io.StringIO()
    monkeypatch.setattr(log.sys, "stdout", buffer)
    monkeypatch.setenv("LOG_TIMEZONE", "Asia/Kathmandu")
    log.setup_logging("test-service")
    handler = logging.getLogger().handlers[0]
    try:
        for created in (1765217700.0, 1765246500.0):  # 00:00 and 08:00 in Kathmandu
            record = logging.LogRecord("backend.x", logging.INFO, __file__, 1, "x", None, None)
            record.created = created
            handler.handle(record)
    finally:
        logging.getLogger().handlers.clear()
    first, second = buffer.getvalue().splitlines()
    assert first.startswith("2025-12-09 12:00:00.000 AM +05:45")
    assert second.startswith("2025-12-09 08:00:00.000 AM +05:45")


def test_trace_context_closed_from_another_context_does_not_raise():
    # A stream holding a trace context may be closed by gRPC from another
    # context; resetting must not raise there (it would surface at cleanup).
    import contextvars

    manager = log.trace_context("t-2")
    contextvars.copy_context().run(manager.__enter__)
    contextvars.copy_context().run(manager.__exit__, None, None, None)


def test_the_web_app_startup_line_names_turn_settings_but_never_secrets(monkeypatch):
    from backend.orchestrator import turns
    secrets = {"GEMINI_API_KEY": "AIza-secret-1", "TAVILY_API_KEY": "tvly-secret-3",
               "VAPID_PRIVATE_KEY": "vapid-secret-4"}
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("VAPID_SUBJECT", "mailto:x@example.com")

    line = turns.startup_summary()

    assert "model=gemini-test" in line and "web_search=on" in line and "push=on" in line
    assert "max_input_tokens=" in line and "embeddings=" in line
    assert not any(value in line for value in secrets.values())
