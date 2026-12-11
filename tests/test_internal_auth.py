"""Services trust only the orchestrator's internal token and the identity it sends."""

import asyncio
import socket

import grpc
import pytest

from backend import internal_auth

TOKEN = "internal-test-token"


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def _serve(seen, users):
    async def who(request, context):
        seen.append((internal_auth.current_user_id(), internal_auth.current_timezone()))
        return b"ok"

    async def public(request, context):
        return b"public"

    async def stream(request, context):
        yield b"one"

    async def upload(requests, context):
        return b"never"

    handler = grpc.method_handlers_generic_handler("test.Svc", {
        "Who": grpc.unary_unary_rpc_method_handler(who),
        "Public": grpc.unary_unary_rpc_method_handler(public),
        "TokenOnly": grpc.unary_unary_rpc_method_handler(public),
        "Stream": grpc.unary_stream_rpc_method_handler(stream),
        "Upload": grpc.stream_unary_rpc_method_handler(upload),
    })
    server = grpc.aio.server(interceptors=[internal_auth.InternalInterceptor(
        public_methods=frozenset({"/test.Svc/Public"}),
        token_only_methods=frozenset({"/test.Svc/TokenOnly"}),
        internal_token=TOKEN,
        on_user=lambda user_id, timezone: users.append((user_id, timezone)),
    )])
    server.add_generic_rpc_handlers((handler,))
    port = _port()
    server.add_insecure_port(f"127.0.0.1:{port}")
    await server.start()
    return server, grpc.aio.insecure_channel(f"127.0.0.1:{port}")


def _code(call):
    async def run():
        try:
            await call
        except grpc.aio.AioRpcError as exc:
            return exc.code()
        return grpc.StatusCode.OK
    return run()


def test_internal_interceptor_default_denies_and_refuses_streaming():
    async def scenario():
        seen, users = [], []
        server, channel = await _serve(seen, users)
        try:
            who = channel.unary_unary("/test.Svc/Who")
            ident = (("x-internal-token", TOKEN), ("x-user-id", "7"),
                     ("x-user-tz", "Asia/Kathmandu"))
            assert await _code(who(b"", metadata=())) == grpc.StatusCode.UNAUTHENTICATED
            assert await _code(who(b"", metadata=(("x-internal-token", "wrong"),
                                                  ("x-user-id", "7")))) \
                == grpc.StatusCode.UNAUTHENTICATED
            assert await _code(who(b"", metadata=(("x-internal-token", TOKEN),))) \
                == grpc.StatusCode.UNAUTHENTICATED
            assert await _code(who(b"", metadata=(("x-internal-token", TOKEN),
                                                  ("x-user-id", "0")))) \
                == grpc.StatusCode.UNAUTHENTICATED
            assert await who(b"", metadata=ident) == b"ok"
            assert seen == [(7, "Asia/Kathmandu")] and users == [(7, "Asia/Kathmandu")]

            assert await channel.unary_unary("/test.Svc/Public")(b"") == b"public"
            token_only = channel.unary_unary("/test.Svc/TokenOnly")
            assert await _code(token_only(b"")) == grpc.StatusCode.UNAUTHENTICATED
            assert await token_only(b"", metadata=(("x-internal-token", TOKEN),)) == b"public"

            stream = channel.unary_stream("/test.Svc/Stream")
            assert [r async for r in stream(b"", metadata=ident)] == [b"one"]
            assert await _code(stream(b"", metadata=()).read()) == grpc.StatusCode.UNAUTHENTICATED
            upload = channel.stream_unary("/test.Svc/Upload")
            assert await _code(upload(iter([b"x"]), metadata=ident)) \
                == grpc.StatusCode.UNIMPLEMENTED
        finally:
            await channel.close()
            await server.stop(None)

    asyncio.run(scenario())


def test_an_empty_internal_token_refuses_everything_but_public():
    with pytest.raises(ValueError, match="INTERNAL_SERVICE_TOKEN"):
        internal_auth.InternalInterceptor(internal_token="")


def test_public_methods_get_a_trace_and_failure_logging_too(caplog):
    # Ported from chat's interceptor tests: auth's public methods (Login) still
    # carry the trace id and log an unexpected failure with their name.
    import logging

    from shared_common.common.log import get_trace_id

    seen = []

    async def failing(request, context):
        seen.append(get_trace_id())
        raise RuntimeError("boom")

    async def scenario():
        handler = grpc.method_handlers_generic_handler(
            "test.Svc", {"Login": grpc.unary_unary_rpc_method_handler(failing)})
        server = grpc.aio.server(interceptors=[internal_auth.InternalInterceptor(
            public_methods=frozenset({"/test.Svc/Login"}), internal_token=TOKEN)])
        server.add_generic_rpc_handlers((handler,))
        port = _port()
        server.add_insecure_port(f"127.0.0.1:{port}")
        await server.start()
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        try:
            call = channel.unary_unary("/test.Svc/Login")(b"", metadata=(("x-trace-id", "t-login"),))
            assert await _code(call) == grpc.StatusCode.UNKNOWN
        finally:
            await channel.close()
            await server.stop(None)

    with caplog.at_level(logging.ERROR):
        asyncio.run(scenario())
    assert seen == ["t-login"]
    assert [r.getMessage() for r in caplog.records
            if r.levelno == logging.ERROR and r.name == "backend.internal_auth"] \
        == ["RPC Login failed"]
