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
