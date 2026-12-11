"""The records service: its own contract, its own database, default deny."""

import grpc

from backend import sqlcipher
from backend.generated import records_pb2
from tests.records.conftest import code_of


def test_call_without_internal_token_is_unauthenticated(run_records):
    async def scenario(stub, meta):
        assert await code_of(stub.ListRecordTypes(records_pb2.Empty())) \
            == grpc.StatusCode.UNAUTHENTICATED
    run_records(scenario)


def test_call_without_user_id_is_unauthenticated(run_records):
    async def scenario(stub, meta):
        token_only = meta(1)[:1]
        assert await code_of(stub.ListRecordTypes(records_pb2.Empty(), metadata=token_only)) \
            == grpc.StatusCode.UNAUTHENTICATED
    run_records(scenario)


def test_list_record_types_has_no_books_when_switched_off(run_records, monkeypatch):
    monkeypatch.delenv("RECORDS_BOOKS_ENABLED", raising=False)

    async def scenario(stub, meta):
        types = await stub.ListRecordTypes(records_pb2.Empty(), metadata=meta(1))
        names = [t.name for t in types.types]
        assert "book" not in names and {"journal", "tracker"} <= set(names)
    run_records(scenario)


def test_snapshot_streams_a_readable_encrypted_copy(run_records, records_db, tmp_path):
    copy = tmp_path / "copy.db"

    async def scenario(stub, meta):
        chunks = [c.data async for c in stub.Snapshot(records_pb2.Empty(), metadata=meta(1)[:1])]
        assert chunks and all(len(c) <= 1024 * 1024 for c in chunks)
        copy.write_bytes(b"".join(chunks))
    run_records(scenario)

    assert copy.read_bytes()[:16] != b"SQLite format 3\x00"  # still encrypted
    conn = sqlcipher.connect(str(copy))
    try:
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'idempotency_keys'").fetchone()
    finally:
        conn.close()
