"""Log a failed call to the chat service from the web app.

Expected answers (not found, invalid input, not logged in, ...) are part of
normal use and go to DEBUG. Anything else becomes a 503 for the user and an
ERROR here, with the method and status code. The details are left out: they
may hold user text, and the service logs the failure itself under the same
trace id.
"""

import logging

import grpc

logger = logging.getLogger(__name__)

EXPECTED = frozenset({
    grpc.StatusCode.INVALID_ARGUMENT,
    grpc.StatusCode.NOT_FOUND,
    grpc.StatusCode.ALREADY_EXISTS,
    grpc.StatusCode.FAILED_PRECONDITION,
    grpc.StatusCode.UNAUTHENTICATED,
    grpc.StatusCode.PERMISSION_DENIED,
    grpc.StatusCode.RESOURCE_EXHAUSTED,
})


def log_rpc_failure(method: str, exc: grpc.aio.AioRpcError) -> None:
    code = exc.code()
    if code in EXPECTED:
        logger.debug("gRPC %s answered %s", method, code.name)
    else:
        logger.error("gRPC %s failed: %s", method, code.name)
