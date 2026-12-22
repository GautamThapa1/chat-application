"""The library's documents port over the RAG service's stub."""

from types import SimpleNamespace
from unittest.mock import Mock

import grpc
import pytest

from backend.generated import rag_pb2
from backend.llm import ports
from backend.orchestrator.grpc_session import Identity
from backend.orchestrator.llm_ports import turn_identity
from backend.orchestrator.rag_client import RagClient
from tests.orchestrator.fake_auth import rpc_error

PASSAGE = rag_pb2.Passage(document_id=7, chunk_no=2, page=3, title="Lease", text="Rent.")
AS_DICT = {"document_id": 7, "chunk_no": 2, "page": 3, "title": "Lease", "text": "Rent."}


@pytest.fixture
def stub():
    return SimpleNamespace(
        SearchDocuments=Mock(return_value=rag_pb2.SearchDocumentsResponse(
            passages=[PASSAGE], pending=1)),
        ReadDocument=Mock(return_value=rag_pb2.ReadDocumentResponse(
            title="Lease", pages=9, total_chunks=20, passages=[PASSAGE])),
        ListDocuments=Mock(return_value=rag_pb2.Documents(documents=[
            rag_pb2.Document(id=7, title="Lease", pages=9, status="ready")], total=1)),
        HasDocuments=Mock(return_value=rag_pb2.HasDocumentsResponse(
            any=True, titles=["Lease"])))


@pytest.fixture
def as_user():
    with turn_identity(Identity(user_id=5, timezone="UTC")):
        yield


def test_answers_are_plain_dicts_for_the_turns_user(stub, as_user):
    client = RagClient(stub)
    assert isinstance(client, ports.DocumentsPort)
    assert client.search_documents(5, "rent", 7, 4) == {"passages": [AS_DICT], "pending": 1}
    sent = stub.SearchDocuments.call_args
    assert (sent.args[0].query, sent.args[0].document_id, sent.args[0].limit) == ("rent", 7, 4)
    assert dict(sent.kwargs["metadata"])["x-user-id"] == "5"
    assert client.read_document(5, 7, 2) == {
        "title": "Lease", "pages": 9, "total_chunks": 20, "passages": [AS_DICT]}
    assert client.list_documents(5) == [
        {"document_id": 7, "title": "Lease", "pages": 9, "status": "ready"}]
    assert client.document_titles(5) == ["Lease"]
    assert stub.HasDocuments.call_args.kwargs["timeout"] == 2


def test_another_user_or_no_turn_is_refused_before_a_call(stub):
    client = RagClient(stub)
    with pytest.raises(PermissionError):
        client.document_titles(5)
    with turn_identity(Identity(user_id=5, timezone="UTC")), pytest.raises(PermissionError):
        client.search_documents(6, "rent")
    stub.SearchDocuments.assert_not_called()
    stub.HasDocuments.assert_not_called()


@pytest.mark.parametrize("code, error", [
    (grpc.StatusCode.NOT_FOUND, ports.InvalidInput),
    (grpc.StatusCode.INVALID_ARGUMENT, ports.InvalidInput),
    (grpc.StatusCode.UNAVAILABLE, ports.DocumentsUnavailable),
    (grpc.StatusCode.DEADLINE_EXCEEDED, ports.DocumentsUnavailable)])
def test_errors(stub, as_user, code, error):
    stub.ReadDocument.side_effect = rpc_error(code, "Document not found.")
    with pytest.raises(error):
        RagClient(stub).read_document(5, 7)
