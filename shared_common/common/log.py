# shared_common/common/log.py
import json
import logging
import os
import sys
import uuid
from contextlib import contextmanager
from collections.abc import Iterator
from contextvars import ContextVar
from datetime import datetime, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_request_id: ContextVar[str] = ContextVar("request_id", default="-") # creating unique id for each user
_service = "app"


class _Context(logging.Filter):
    """Auto adds the fields to every log"""
    def filter(self, record: logging.LogRecord) -> bool:
        record.service = _service # it answers which service
        record.request_id = _request_id.get()
        return True


# The zone log times are written in (LOG_TIMEZONE, an IANA name such as
# Asia/Kathmandu); set by setup_logging, UTC by default or if unknown.
_zone = timezone.utc


def _log_zone() -> tuple[tzinfo, str | None]:
    """The LOG_TIMEZONE zone, and a warning to log if the name is unknown."""
    name = os.getenv("LOG_TIMEZONE", "UTC").strip() or "UTC"
    if name.upper() == "UTC":
        return timezone.utc, None
    try:
        return ZoneInfo(name), None
    except (ZoneInfoNotFoundError, ValueError):
        return timezone.utc, f"Unknown LOG_TIMEZONE {name!r}; logging in UTC."


def _log_time(record: logging.LogRecord) -> str:
    """ISO time for JSON lines: 2026-12-09T15:04:29.050+05:45 in LOG_TIMEZONE
    (2026-12-09T09:19:29.050Z in UTC), for tools that read the field."""
    moment = datetime.fromtimestamp(record.created, _zone)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _clock_time(record: logging.LogRecord) -> str:
    """2026-12-09 03:04:29.050 PM +05:45: the 12-hour clock for people reading
    the text logs, with the offset (or UTC) so a time is never ambiguous."""
    moment = datetime.fromtimestamp(record.created, _zone)
    offset = moment.strftime("%z")
    zone = "UTC" if offset == "+0000" else f"{offset[:3]}:{offset[3:]}"
    return (f"{moment:%Y-%m-%d %I:%M:%S}.{moment.microsecond // 1000:03d} "
            f"{moment:%p} {zone}")


class _TextFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: N802 (logging's name)
        return _clock_time(record)


# Structured fields some lines carry (extra=...), copied into JSON lines.
EXTRAS = ("turn", "http", "route", "health")


class _JsonFormatter(logging.Formatter):
    """One JSON object per line (LOG_FORMAT=json), for searching logs by field."""

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": _log_time(record),
            "level": record.levelname,
            "service": getattr(record, "service", _service),
            "trace": getattr(record, "request_id", "-"),
            "logger": record.name,
            "message": record.getMessage(),
        }
        line.update({key: getattr(record, key) for key in EXTRAS if hasattr(record, key)})
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


def setup_logging(service: str) -> None:
    """Call once in each entry point (main.py, worker.py)."""
    global _service, _zone
    _service = service
    _zone, zone_warning = _log_zone()

    handler = logging.StreamHandler(sys.stdout)
    if os.getenv("LOG_FORMAT", "text").strip().lower() == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(_TextFormatter(
            "%(asctime)s %(levelname)-7s [%(service)s] [%(request_id)s] %(name)s: %(message)s"))
    handler.addFilter(_Context())

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        handlers=[handler],
        force=True,          # replaces any earlier basicConfig, if new is added
    )
    _adopt_uvicorn()
    if zone_warning:
        logging.getLogger(__name__).warning(zone_warning)


class _QuietServer(logging.Filter):
    """Drop uvicorn's per-connection lines: they hold client addresses, and the
    app logs connections and requests itself (websocket.py, request_log.py)."""
    _NOISE = ('"WebSocket ', "connection open", "connection closed")

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(part in message for part in self._NOISE)


def _adopt_uvicorn() -> None:
    """uvicorn's own lines go through our handler, in our format; its access
    log is off (request_log.py writes one line per API request instead)."""
    for name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
    error = logging.getLogger("uvicorn.error")
    if not any(isinstance(f, _QuietServer) for f in error.filters):
        error.addFilter(_QuietServer())
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False
    access.disabled = True


@contextmanager
def trace_context(trace_id: str | None = None) -> Iterator[str]:
    value = trace_id if trace_id is not None else uuid.uuid4().hex[:12]
    token = _request_id.set(value)
    try:
        yield value
    finally:
        try:
            _request_id.reset(token)
        except ValueError:  # closed from another context (gRPC cleanup): nothing to restore
            pass


def set_request_id(value: str | None = None) -> str:
    """Start a trace (no argument) or continue one (pass the incoming ID)."""
    rid = value or uuid.uuid4().hex[:12]
    _request_id.set(rid)
    return rid


def get_trace_id() -> str:
    return _request_id.get()


def get_request_id() -> str:
    return get_trace_id()