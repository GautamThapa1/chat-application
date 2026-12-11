import socket

import grpc
import pytest
import pytest_asyncio

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2, chat_pb2_grpc
from backend.chat import chat_service, db
from backend.chat.grpc_test_support import internal_metadata

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
MB8 = 8 * 1024 * 1024


@pytest.fixture
def service_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("DATABASE_KEY", "test-database-key")
    db.init_db()


@pytest_asyncio.fixture
async def stub(service_db):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = chat_service.create_server(port=port, host="127.0.0.1")
    await server.start()
    channel = grpc.aio.insecure_channel(
        f"127.0.0.1:{port}",
        options=[
            ("grpc.max_receive_message_length", MB8),
            ("grpc.max_send_message_length", MB8),
        ],
    )
    try:
        yield chat_pb2_grpc.ChatServiceStub(channel)
    finally:
        await channel.close()
        await server.stop(grace=None)


def _user(name):
    user_id = make_user(name, "correct-horse")
    conv = db.create_conversation(user_id, "c")
    meta = internal_metadata(user_id)
    return meta, conv["id"]


def _save(stub, meta, conv, data=PNG, upload_id="u1"):
    return stub.SaveAttachment(
        chat_pb2.SaveAttachmentRequest(
            conversation_id=conv, upload_id=upload_id, filename="a.png", data=data
        ),
        metadata=meta,
    )


@pytest.mark.asyncio
async def test_save_get_delete_round_trip(stub):
    meta, conv = _user("alice")
    info = await _save(stub, meta, conv)
    assert (info.mime, info.filename, info.size_bytes) == ("image/png", "a.png", len(PNG))
    got = await stub.GetAttachment(
        chat_pb2.GetAttachmentRequest(attachment_id=info.id), metadata=meta
    )
    assert (got.mime, got.filename, got.data) == ("image/png", "a.png", PNG)
    deleted = await stub.DeleteAttachment(
        chat_pb2.DeleteAttachmentRequest(attachment_id=info.id), metadata=meta
    )
    assert deleted.success
    with pytest.raises(grpc.RpcError) as err:
        await stub.GetAttachment(
            chat_pb2.GetAttachmentRequest(attachment_id=info.id), metadata=meta
        )
    assert err.value.code() == grpc.StatusCode.NOT_FOUND


@pytest.mark.asyncio
async def test_get_foreign_attachment_is_not_found(stub):
    meta_a, conv = _user("alice")
    meta_b, _ = _user("bob")
    info = await _save(stub, meta_a, conv)
    for call, req in (
        (stub.GetAttachment, chat_pb2.GetAttachmentRequest(attachment_id=info.id)),
        (stub.DeleteAttachment, chat_pb2.DeleteAttachmentRequest(attachment_id=info.id)),
    ):
        with pytest.raises(grpc.RpcError) as err:
            await call(req, metadata=meta_b)
        assert err.value.code() == grpc.StatusCode.NOT_FOUND
    with pytest.raises(grpc.RpcError) as err:
        await stub.GetAttachment(
            chat_pb2.GetAttachmentRequest(attachment_id=99999), metadata=meta_a
        )
    assert err.value.code() == grpc.StatusCode.NOT_FOUND


@pytest.mark.asyncio
async def test_save_rejects_non_image(stub):
    meta, conv = _user("alice")
    with pytest.raises(grpc.RpcError) as err:
        await _save(stub, meta, conv, data=b"GIF89a....")
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "PNG, JPEG and PDF" in err.value.details()


@pytest.mark.asyncio
async def test_save_rejects_blank_upload_id(stub):
    meta, conv = _user("alice")
    with pytest.raises(grpc.RpcError) as err:
        await _save(stub, meta, conv, upload_id="  ")
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_save_is_idempotent_per_upload_id(stub):
    meta, conv = _user("alice")
    first = await _save(stub, meta, conv)
    second = await _save(stub, meta, conv)
    assert first.id == second.id


@pytest.mark.asyncio
async def test_unauthenticated_calls_are_refused(stub):
    calls = (
        lambda: stub.SaveAttachment(chat_pb2.SaveAttachmentRequest()),
        lambda: stub.GetAttachment(chat_pb2.GetAttachmentRequest(attachment_id=1)),
        lambda: stub.DeleteAttachment(chat_pb2.DeleteAttachmentRequest(attachment_id=1)),
    )
    for call in calls:  # no internal token, no user: refused before the handler
        with pytest.raises(grpc.RpcError) as err:
            await call()
        assert err.value.code() == grpc.StatusCode.UNAUTHENTICATED


@pytest.mark.asyncio
async def test_five_mb_payload_passes_transport(stub):
    meta, conv = _user("alice")
    big = PNG + b"\x01" * (4_000_000 - len(PNG))
    info = await _save(stub, meta, conv, data=big)
    got = await stub.GetAttachment(
        chat_pb2.GetAttachmentRequest(attachment_id=info.id), metadata=meta
    )
    assert got.data == big


@pytest.mark.asyncio
async def test_save_attachment_rpc_returns_pages_for_a_pdf(stub):
    import io

    import pypdf

    writer = pypdf.PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=72, height=72)
    out = io.BytesIO()
    writer.write(out)
    meta, conv = _user("pdfuser")

    info = await stub.SaveAttachment(
        chat_pb2.SaveAttachmentRequest(
            conversation_id=conv, upload_id="p1", filename="n.pdf", data=out.getvalue()
        ),
        metadata=meta,
    )
    assert (info.mime, info.pages) == ("application/pdf", 3)
    png = await _save(stub, meta, conv, upload_id="p2")
    assert (png.mime, png.pages) == ("image/png", 0)
    got = await stub.GetAttachment(
        chat_pb2.GetAttachmentRequest(attachment_id=info.id), metadata=meta
    )
    assert got.mime == "application/pdf" and got.data == out.getvalue()
