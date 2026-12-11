"""The auth service's gRPC server."""

from __future__ import annotations

import grpc

from backend.auth.servicer import PUBLIC_METHODS, TOKEN_ONLY_METHODS, AuthServicer
from backend.generated import auth_pb2_grpc
from backend.internal_auth import InternalInterceptor

MAX_MESSAGE_BYTES = 1024 * 1024  # sign-in messages are small


def create_server(port: int = 50053, host: str = "127.0.0.1") -> grpc.aio.Server:
    server = grpc.aio.server(
        interceptors=[InternalInterceptor(
            public_methods=PUBLIC_METHODS, token_only_methods=TOKEN_ONLY_METHODS)],
        options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                 ("grpc.max_send_message_length", MAX_MESSAGE_BYTES)],
    )
    auth_pb2_grpc.add_AuthServiceServicer_to_server(AuthServicer(), server)
    server.add_insecure_port(f"{host}:{port}")
    return server
