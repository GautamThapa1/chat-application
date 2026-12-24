from types import SimpleNamespace
from unittest.mock import AsyncMock

import grpc
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from tests.orchestrator.fake_auth import USER_METADATA, FakeAuth
from backend.orchestrator.attachments import router
from backend.orchestrator.rate_limit import limiter, reset_limits

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 20
JPEG = b"\xff\xd8\xff\xe0" + b"x" * 20


def rpc_error(code, details="boom"):
    return grpc.aio.AioRpcError(
        code, grpc.aio.Metadata(), grpc.aio.Metadata(), details=details
    )


@pytest.fixture
def env():
    reset_limits()
    stub = SimpleNamespace(
        SaveAttachment=AsyncMock(
            return_value=SimpleNamespace(
                id=7, mime="image/png", filename="a.png", size_bytes=28, pages=0
            )
        ),
        GetAttachment=AsyncMock(
            return_value=SimpleNamespace(
                mime="image/jpeg", filename="a.png", data=JPEG
            )
        ),
        DeleteAttachment=AsyncMock(return_value=SimpleNamespace(success=True)),
    )
    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.state.grpc_stub = stub
    app.state.auth_stub = FakeAuth()
    app.include_router(router)
    client = TestClient(app)
    client.cookies.set("session", "user-session")
    return client, stub


def upload(client, data, name="a.png", upload_id="u1", ctype="image/png"):
    return client.post(
        "/api/conversations/3/attachments",
        files={"file": (name, data, ctype)},
        data={"upload_id": upload_id},
    )


def test_upload_accepts_png_and_jpeg(env):
    client, stub = env
    r = upload(client, PNG)
    assert r.status_code == 201
    assert r.json() == {
        "id": 7, "mime": "image/png", "filename": "a.png", "size_bytes": 28,
        "pages": 0,
    }
    req = stub.SaveAttachment.await_args.args[0]
    assert (req.conversation_id, req.upload_id, req.data) == (3, "u1", PNG)
    assert stub.SaveAttachment.await_args.kwargs["metadata"] == USER_METADATA
    assert upload(client, JPEG, "b.jpg", "u2", "image/jpeg").status_code == 201


def test_upload_rejects_text_named_png(env):
    client, stub = env
    r = upload(client, b"hello, not an image", "evil.png", ctype="image/png")
    assert r.status_code == 400
    stub.SaveAttachment.assert_not_awaited()


def test_upload_rejects_empty_and_oversized(env, monkeypatch):
    client, stub = env
    monkeypatch.setenv("MAX_IMAGE_BYTES", "100")
    assert upload(client, b"").status_code == 400
    assert upload(client, PNG + b"y" * 200).status_code == 413
    stub.SaveAttachment.assert_not_awaited()


def test_upload_validates_upload_id(env):
    client, stub = env
    assert upload(client, PNG, upload_id="x" * 65).status_code in (400, 422)
    r = client.post(
        "/api/conversations/3/attachments", files={"file": ("a.png", PNG)}
    )
    assert r.status_code in (400, 422)
    stub.SaveAttachment.assert_not_awaited()


def test_upload_sanitises_filename(env):
    client, stub = env
    upload(client, PNG, name="../..\\x\x01" + "n" * 200 + ".png")
    name = stub.SaveAttachment.await_args.args[0].filename
    assert len(name) <= 120
    assert "/" not in name and "\\" not in name and "\x01" not in name


def test_upload_requires_login(env):
    client, stub = env
    client.cookies.clear()
    assert upload(client, PNG).status_code == 401
    stub.SaveAttachment.assert_not_awaited()


def test_upload_maps_grpc_errors(env):
    client, stub = env
    stub.SaveAttachment.side_effect = rpc_error(grpc.StatusCode.NOT_FOUND, "nope")
    assert upload(client, PNG).status_code == 404
    stub.SaveAttachment.side_effect = rpc_error(grpc.StatusCode.INTERNAL, "secret")
    r = upload(client, PNG)
    assert r.status_code == 503 and "secret" not in r.text


def test_upload_maps_already_exists_to_409_with_the_service_detail(env):
    client, stub = env
    stub.SaveAttachment.side_effect = rpc_error(
        grpc.StatusCode.ALREADY_EXISTS, "This upload id was used for other data."
    )
    r = upload(client, PNG)
    assert r.status_code == 409
    assert r.json()["detail"] == "This upload id was used for other data."


def test_upload_is_rate_limited(env):
    client, _ = env
    codes = [upload(client, PNG, upload_id=f"u{i}").status_code for i in range(21)]
    assert codes[:20] == [201] * 20 and codes[20] == 429


def test_download_sets_nosniff_and_stored_mime(env):
    client, _ = env
    r = client.get("/api/attachments/7")
    assert r.status_code == 200
    assert r.content == JPEG
    assert r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["content-disposition"] == "inline"
    assert r.headers["content-security-policy"] == "sandbox"
    assert r.headers["cache-control"] == "private, max-age=3600"


def test_download_other_users_attachment_is_404(env):
    client, stub = env
    stub.GetAttachment.side_effect = rpc_error(grpc.StatusCode.NOT_FOUND, "Not found.")
    assert client.get("/api/attachments/99").status_code == 404


def test_download_requires_login(env):
    client, stub = env
    client.cookies.clear()
    assert client.get("/api/attachments/7").status_code == 401
    stub.GetAttachment.assert_not_awaited()


def test_delete_round_trip(env):
    client, stub = env
    r = client.delete("/api/attachments/7")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert stub.DeleteAttachment.await_args.args[0].attachment_id == 7
    stub.DeleteAttachment.return_value = SimpleNamespace(success=False)
    assert client.delete("/api/attachments/7").status_code == 404


def test_delete_requires_login(env):
    client, stub = env
    client.cookies.clear()
    assert client.delete("/api/attachments/7").status_code == 401
    stub.DeleteAttachment.assert_not_awaited()


def multipart_body(data, boundary="BND"):
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="upload_id"\r\n\r\nu1\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="a.png"\r\nContent-Type: image/png\r\n\r\n'
    ).encode()
    return head, data, f"\r\n--{boundary}--\r\n".encode()


def chunked_upload(client, data, pulled=None, piece=1000):
    head, data, tail = multipart_body(data)

    def body():
        yield head
        for i in range(0, len(data), piece):
            if pulled is not None:
                pulled.append(i)
            yield data[i : i + piece]
        yield tail

    return client.post(
        "/api/conversations/3/attachments",
        content=body(),
        headers={"content-type": "multipart/form-data; boundary=BND"},
    )


FILE_PART = (b'--B\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n\r\n')
MULTIPART = [(b"content-type", b"multipart/form-data; boundary=B")]


def test_upload_chunked_oversized_body_is_rejected_without_content_length(
    env, monkeypatch
):
    client, stub = env
    monkeypatch.setenv("MAX_IMAGE_BYTES", "100")
    r = chunked_upload(client, PNG + b"y" * 1_000_000)
    assert r.status_code == 413
    stub.SaveAttachment.assert_not_awaited()


@pytest.mark.asyncio
async def test_bounded_form_stops_reading_after_the_limit():
    from fastapi import HTTPException
    from starlette.requests import Request

    from backend.orchestrator.attachments import _bounded_form

    pulled = []

    async def receive():
        pulled.append(1)
        body = FILE_PART.ljust(1000, b"x") if len(pulled) == 1 else b"x" * 1000
        return {"type": "http.request", "body": body, "more_body": True}

    scope = {"type": "http", "method": "POST", "headers": MULTIPART, "query_string": b""}
    with pytest.raises(HTTPException) as caught:
        await _bounded_form(Request(scope, receive), 5000)
    assert caught.value.status_code == 413
    assert len(pulled) == 6  # stopped on the first chunk past 5000 bytes


def test_upload_chunked_within_limit_works(env):
    client, stub = env
    assert chunked_upload(client, PNG).status_code == 201
    assert stub.SaveAttachment.await_args.args[0].data == PNG


PDF = b"%PDF-1.4\n" + b"x" * 40


def test_upload_accepts_a_pdf_and_returns_pages(env):
    client, stub = env
    stub.SaveAttachment.return_value = SimpleNamespace(
        id=8, mime="application/pdf", filename="n.pdf", size_bytes=len(PDF), pages=3
    )
    r = upload(client, PDF, "n.pdf", "u9", "application/pdf")
    assert r.status_code == 201
    assert r.json() == {
        "id": 8, "mime": "application/pdf", "filename": "n.pdf",
        "size_bytes": len(PDF), "pages": 3,
    }
    assert stub.SaveAttachment.await_args.args[0].data == PDF


@pytest.mark.parametrize("name,ctype", [
    ("notes.pdf", "application/pdf"),
    ("notes.txt", "text/plain"),
    ("page.pdf", "image/png"),
])
def test_upload_rejects_text_posing_as_a_pdf(env, name, ctype):
    client, stub = env
    r = upload(client, b"just text, not a pdf", name, "u3", ctype)
    assert r.status_code == 400
    assert r.json()["detail"] == "Only PNG, JPEG and PDF files are allowed."
    stub.SaveAttachment.assert_not_awaited()


def test_pdf_download_is_an_attachment_with_sandbox_headers(env):
    client, stub = env
    stub.GetAttachment.return_value = SimpleNamespace(
        mime="application/pdf", filename='../evil"\n.pdf', data=PDF
    )
    r = client.get("/api/attachments/7")
    assert r.status_code == 200 and r.content == PDF
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"] == 'attachment; filename="attachment-7.pdf"'
    assert r.headers["content-security-policy"] == "sandbox"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "private, max-age=3600"
    assert "evil" not in " ".join(r.headers.values())


def test_foreign_pdf_download_is_404(env):
    client, stub = env
    stub.GetAttachment.side_effect = rpc_error(grpc.StatusCode.NOT_FOUND, "Not found.")
    assert client.get("/api/attachments/123").status_code == 404
