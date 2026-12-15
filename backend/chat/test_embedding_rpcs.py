"""The embedding job RPCs the orchestrator's worker uses (plan 3, task 3)."""

import os

import grpc
import pytest

from backend.chat import db, text_items
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.generated import chat_pb2
from backend.llm.embeddings import EMBEDDING_DIMENSIONS, note_content_hash


def _token_only():
    return (("x-internal-token", os.environ["INTERNAL_SERVICE_TOKEN"]),)


def test_a_saved_note_is_claimed_stored_and_then_done(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    note = db.save_note(user_id, "Boiler", "service in May")

    jobs = stub.ClaimEmbeddingJobs(
        chat_pb2.ClaimEmbeddingJobsRequest(limit=10, lease_owner="w1"),
        metadata=_token_only()).jobs
    assert [(j.item_id, j.user_id, j.kind, j.title) for j in jobs] == [
        (note, user_id, "note", "Boiler")]

    stored = stub.StoreEmbedding(chat_pb2.StoreEmbeddingRequest(
        kind="note", item_id=note, vector=[0.1] * EMBEDDING_DIMENSIONS,
        model="m", content_hash=note_content_hash("Boiler", "service in May")),
        metadata=metadata)
    assert stored.indexed
    again = stub.ClaimEmbeddingJobs(
        chat_pb2.ClaimEmbeddingJobsRequest(limit=10, lease_owner="w1"),
        metadata=_token_only()).jobs
    assert list(again) == []


def test_store_embedding_is_scoped_to_the_callers_user(grpc_runtime):
    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    note = db.save_note(user_id, "Mine", "text")
    from backend.chat.grpc_test_support import internal_metadata, make_user

    other = make_user("intruder", "x")
    stored = stub.StoreEmbedding(chat_pb2.StoreEmbeddingRequest(
        kind="note", item_id=note, vector=[0.1] * EMBEDDING_DIMENSIONS,
        model="m", content_hash=note_content_hash("Mine", "text")),
        metadata=internal_metadata(other))
    assert not stored.indexed


def test_a_failed_job_waits_before_it_is_claimed_again(grpc_runtime):
    user_id, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    note = db.save_note(user_id, "Later", "text")
    stub.ClaimEmbeddingJobs(chat_pb2.ClaimEmbeddingJobsRequest(limit=10, lease_owner="w1"),
                            metadata=_token_only())
    stub.FailEmbedding(chat_pb2.FailEmbeddingRequest(item_id=note, error="TimeoutError"),
                       metadata=_token_only())
    assert list(stub.ClaimEmbeddingJobs(
        chat_pb2.ClaimEmbeddingJobsRequest(limit=10, lease_owner="w2"),
        metadata=_token_only()).jobs) == []


def test_claiming_needs_the_internal_token(grpc_runtime):
    _, _, _, _, start_server = grpc_runtime
    stub = start_server(_Client())
    with pytest.raises(grpc.RpcError) as error:
        stub.ClaimEmbeddingJobs(chat_pb2.ClaimEmbeddingJobsRequest(limit=1))
    assert error.value.code() == grpc.StatusCode.UNAUTHENTICATED
