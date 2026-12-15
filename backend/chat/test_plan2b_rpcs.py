"""Chat RPCs the web app needs once items live in records (plan 2b, task 5a)."""

import grpc
import pytest

from backend.chat import clear_cards, db
from backend.chat.checkpoint_store import thread_id_for
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.chat.test_turn_rpcs import _put
from backend.generated import chat_pb2


def _ids(user_id, conversation):
    return [m["id"] for m in db.get_conversation_messages(user_id, conversation)]


def test_save_turn_reports_the_reply_and_removed_messages(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    saved = stub.SaveTurn(chat_pb2.SaveTurnRequest(
        conversation_id=conversation, mode="message", request_id="r1", message="q1",
        reply="a1"), metadata=metadata)
    first_user, first_reply = _ids(user_id, conversation)
    assert saved.message_id == first_reply and list(saved.removed_message_ids) == []
    stub.SaveTurn(chat_pb2.SaveTurnRequest(conversation_id=conversation, mode="message",
                                           request_id="r2", message="q2", reply="a2"),
                  metadata=metadata)
    later = _ids(user_id, conversation)[2:]
    edited = stub.SaveTurn(chat_pb2.SaveTurnRequest(
        conversation_id=conversation, mode="edit", request_id="r3", message="q1 again",
        reply="a1 again", message_id=first_user), metadata=metadata)
    assert edited.message_id == _ids(user_id, conversation)[-1]
    assert set(edited.removed_message_ids) >= set(later)
    regenerated = stub.SaveTurn(chat_pb2.SaveTurnRequest(
        conversation_id=conversation, mode="regenerate", request_id="r4", reply="a1 v3",
        assistant_message_id=edited.message_id, replace_assistant_id=edited.message_id),
        metadata=metadata)
    assert regenerated.message_id == edited.message_id


def test_claim_then_finish_a_clear_card(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    clear_cards.request(user_id, conversation, "delete_note", scope="12")
    claim = stub.ClaimClearCard(chat_pb2.ClearCardRequest(
        conversation_id=conversation, action="delete_note", scope="12"), metadata=metadata)
    again = stub.ClaimClearCard(chat_pb2.ClearCardRequest(
        conversation_id=conversation, action="delete_note", scope="12"), metadata=metadata)
    assert claim.key and again.key == claim.key and claim.scope == "12"  # not used up
    stub.FinishClearCard(chat_pb2.ClearCardRequest(
        conversation_id=conversation, action="delete_note", scope="12"), metadata=metadata)
    with pytest.raises(grpc.RpcError) as error:
        stub.ClaimClearCard(chat_pb2.ClearCardRequest(
            conversation_id=conversation, action="delete_note", scope="12"), metadata=metadata)
    assert error.value.code() == grpc.StatusCode.NOT_FOUND


def test_forget_unparked_drops_the_users_unparked_threads(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    thread = thread_id_for(user_id, conversation)
    _put(stub, metadata, thread, "0001")
    stub.ForgetUnparked(chat_pb2.ForgetUnparkedRequest(), metadata=metadata)
    assert not stub.GetCheckpoint(chat_pb2.GetCheckpointRequest(thread_id=thread),
                                  metadata=metadata).found
