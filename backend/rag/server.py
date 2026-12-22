"""RagService over gRPC."""

from __future__ import annotations

import grpc

from backend.generated import rag_pb2, rag_pb2_grpc
from backend.internal_auth import InternalInterceptor

MAX_MESSAGE_BYTES = 8 * 1024 * 1024
TOKEN_ONLY_METHODS = frozenset({"/rag.RagService/DocumentUsage"})


class RagServicer(rag_pb2_grpc.RagServiceServicer):
    async def DocumentUsage(self, request, context):
        return rag_pb2.DocumentUsageResponse()


def create_server(port: int = 50054, host: str = "127.0.0.1") -> grpc.aio.Server:
    server = grpc.aio.server(
        interceptors=[InternalInterceptor(token_only_methods=TOKEN_ONLY_METHODS)],
        options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                 ("grpc.max_send_message_length", MAX_MESSAGE_BYTES)],
    )
    rag_pb2_grpc.add_RagServiceServicer_to_server(RagServicer(), server)
    server.add_insecure_port(f"{host}:{port}")
    return server
