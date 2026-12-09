"""A trace id for every HTTP request.

The id is set for the whole request, so the web app's log lines carry it and
SessionStub sends it to the service (x-trace-id), whose lines carry it too.
It is returned in the X-Trace-Id header, so a user can quote it. A
well-formed incoming X-Trace-Id is kept; anything else is replaced.
"""

import re

from fastapi import Request

from shared_common.common.log import trace_context

TRACE_HEADER = "X-Trace-Id"
_WELL_FORMED = re.compile(r"[A-Za-z0-9_-]{1,64}")


async def trace_requests(request: Request, call_next):
    incoming = request.headers.get(TRACE_HEADER, "")
    with trace_context(incoming if _WELL_FORMED.fullmatch(incoming) else None) as trace_id:
        response = await call_next(request)
        response.headers[TRACE_HEADER] = trace_id
        return response
