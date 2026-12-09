"""A trace id and one log line for every HTTP request.

The id is set for the whole request, so the web app's log lines carry it and
SessionStub sends it to the service (x-trace-id), whose lines carry it too.
It is returned in the X-Trace-Id header, so a user can quote it. A
well-formed incoming X-Trace-Id is kept; anything else is replaced.

Each API request is logged once: method, route template (never the ids in
the path), status and duration. Pages, static files and the health check
are not logged.
"""

import logging
import re
import time

from fastapi import Request

from shared_common.common.log import trace_context

logger = logging.getLogger(__name__)

TRACE_HEADER = "X-Trace-Id"
_QUIET = {"/api/health"}
_WELL_FORMED = re.compile(r"[A-Za-z0-9_-]{1,64}")


async def trace_requests(request: Request, call_next):
    incoming = request.headers.get(TRACE_HEADER, "")
    with trace_context(incoming if _WELL_FORMED.fullmatch(incoming) else None) as trace_id:
        started = time.perf_counter()
        status = 500  # unless a response comes back
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers[TRACE_HEADER] = trace_id
            return response
        finally:
            _log_request(request, status, started)


def _log_request(request: Request, status: int, started: float) -> None:
    path = request.url.path
    if not path.startswith("/api/") or path in _QUIET:
        return
    route = getattr(request.scope.get("route"), "path", None) or "unmatched"
    ms = int((time.perf_counter() - started) * 1000)
    logger.log(
        logging.WARNING if status >= 500 else logging.INFO,
        "HTTP %s %s %d %dms", request.method, route, status, ms,
        extra={"http": {"method": request.method, "route": route, "status": status, "ms": ms}},
    )
