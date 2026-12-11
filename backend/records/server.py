"""RecordsService over gRPC."""

from __future__ import annotations

import asyncio
import os
import tempfile

import grpc
import sqlcipher3

from backend import sqlcipher
from backend.generated import records_pb2, records_pb2_grpc
from backend.internal_auth import InternalInterceptor
from backend.records import store, types

CHUNK_BYTES = 1024 * 1024
MAX_MESSAGE_BYTES = 8 * 1024 * 1024
TOKEN_ONLY_METHODS = frozenset({"/records.RecordsService/Snapshot"})


def _snapshot_bytes() -> bytes:
    """A consistent, still-encrypted copy of the live database."""
    descriptor, path = tempfile.mkstemp(suffix=".db", dir=os.path.dirname(
        os.path.abspath(store.DB_PATH)))
    os.close(descriptor)
    os.unlink(path)
    try:
        source = store.get_connection()
        try:
            target = sqlcipher3.connect(path)
            try:
                sqlcipher.apply_key(target, sqlcipher.database_key())
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()
        with open(path, "rb") as file:
            return file.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)


class RecordsServicer(records_pb2_grpc.RecordsServiceServicer):
    async def ListRecordTypes(self, request, context):
        return records_pb2.RecordTypes(
            types=[records_pb2.RecordType(name=name) for name in types.enabled_types()])

    async def Snapshot(self, request, context):
        data = await asyncio.to_thread(_snapshot_bytes)
        for start in range(0, len(data), CHUNK_BYTES):
            yield records_pb2.SnapshotChunk(data=data[start:start + CHUNK_BYTES])


def create_server(port: int = 50052, host: str = "127.0.0.1") -> grpc.aio.Server:
    server = grpc.aio.server(
        interceptors=[InternalInterceptor(token_only_methods=TOKEN_ONLY_METHODS)],
        options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                 ("grpc.max_send_message_length", MAX_MESSAGE_BYTES)],
    )
    records_pb2_grpc.add_RecordsServiceServicer_to_server(RecordsServicer(), server)
    server.add_insecure_port(f"{host}:{port}")
    return server
