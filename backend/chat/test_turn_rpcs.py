"""The RPCs a turn run by the orchestrator needs from chat (plan 3, task 1)."""

import grpc
import pytest

from backend.chat import db
from backend.chat.checkpoint_store import thread_id_for
from backend.chat.grpc_test_support import make_user
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.generated import chat_pb2


def _put(stub, metadata, thread, checkpoint_id, parent="", body=b"state"):
    return stub.PutCheckpoint(
        chat_pb2.PutCheckpointRequest(
            thread_id=thread, checkpoint_ns="", checkpoint_id=checkpoint_id,
            parent_checkpoint_id=parent, checkpoint_type="msgpack", checkpoint=body,
            metadata_type="msgpack", metadata=b"meta",
        ),
        metadata=metadata,
    )


def test_checkpoint_rpcs_round_trip_and_keep_latest(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    thread = thread_id_for(user_id, conversation)

    _put(stub, metadata, thread, "0001", body=b"first")
    _put(stub, metadata, thread, "0002", parent="0001", body=b"second")
    stub.PutCheckpointWrites(
        chat_pb2.PutCheckpointWritesRequest(
            thread_id=thread, checkpoint_ns="", checkpoint_id="0002", task_id="t1",
            task_path="", replace=False,
            writes=[chat_pb2.CheckpointWrite(idx=0, channel="c", value_type="msgpack",
                                             value=b"w")],
        ),
        metadata=metadata,
    )

    latest = stub.GetCheckpoint(
        chat_pb2.GetCheckpointRequest(thread_id=thread, checkpoint_ns=""), metadata=metadata
    )
    assert latest.found and latest.checkpoint_id == "0002"
    assert latest.checkpoint == b"second" and latest.parent_checkpoint_id == "0001"
    assert [(w.task_id, w.channel, w.value) for w in latest.writes] == [("t1", "c", b"w")]

    older = stub.GetCheckpoint(
        chat_pb2.GetCheckpointRequest(thread_id=thread, checkpoint_ns="", checkpoint_id="0001"),
        metadata=metadata,
    )
    assert older.found and older.checkpoint == b"first"

    stub.KeepLatestCheckpoint(chat_pb2.KeepLatestCheckpointRequest(thread_id=thread),
                              metadata=metadata)
    gone = stub.GetCheckpoint(
        chat_pb2.GetCheckpointRequest(thread_id=thread, checkpoint_ns="", checkpoint_id="0001"),
        metadata=metadata,
    )
    assert not gone.found


def test_checkpoint_rpcs_refuse_another_users_thread(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("other_user", "correct-horse")
    conversation = db.create_conversation(other, "Theirs")["id"]
    thread = thread_id_for(other, conversation)

    with pytest.raises(grpc.RpcError) as error:
        _put(stub, metadata, thread, "0001")
    assert error.value.code() == grpc.StatusCode.NOT_FOUND
    with pytest.raises(grpc.RpcError) as error:
        stub.GetCheckpoint(chat_pb2.GetCheckpointRequest(thread_id=thread), metadata=metadata)
    assert error.value.code() == grpc.StatusCode.NOT_FOUND


def test_reserve_web_search_counts_against_the_callers_limits(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    request = chat_pb2.ReserveWebSearchRequest(daily_limit=2, monthly_limit=100,
                                               user_monthly_limit=100)
    answers = [stub.ReserveWebSearch(request, metadata=metadata).allowed for _ in range(3)]
    assert answers == [True, True, False]


def test_reserve_web_search_refuses_non_positive_limits(grpc_runtime):
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    with pytest.raises(grpc.RpcError) as error:
        stub.ReserveWebSearch(chat_pb2.ReserveWebSearchRequest(), metadata=metadata)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_journal_question_state_round_trips(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]

    empty = stub.GetJournalQuestion(
        chat_pb2.GetJournalQuestionRequest(conversation_id=conversation), metadata=metadata)
    assert not empty.found
    stub.PutJournalQuestion(
        chat_pb2.PutJournalQuestionRequest(conversation_id=conversation,
                                           state_json='{"ids": [3, 1]}'),
        metadata=metadata)
    got = stub.GetJournalQuestion(
        chat_pb2.GetJournalQuestionRequest(conversation_id=conversation), metadata=metadata)
    assert got.found and got.state_json == '{"ids": [3, 1]}'


def test_journal_question_state_refuses_another_users_chat_and_bad_json(grpc_runtime):
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("third_user", "correct-horse")
    theirs = db.create_conversation(other, "Theirs")["id"]
    with pytest.raises(grpc.RpcError) as error:
        stub.PutJournalQuestion(
            chat_pb2.PutJournalQuestionRequest(conversation_id=theirs, state_json="{}"),
            metadata=metadata)
    assert error.value.code() == grpc.StatusCode.NOT_FOUND
    with pytest.raises(grpc.RpcError) as error:
        stub.GetJournalQuestion(
            chat_pb2.GetJournalQuestionRequest(conversation_id=theirs), metadata=metadata)
    assert error.value.code() == grpc.StatusCode.NOT_FOUND


def test_journal_question_state_refuses_bad_json(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    with pytest.raises(grpc.RpcError) as error:
        stub.PutJournalQuestion(
            chat_pb2.PutJournalQuestionRequest(conversation_id=conversation,
                                               state_json="not json"),
            metadata=metadata)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_delete_checkpoint_thread_drops_it_and_refuses_others(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    thread = thread_id_for(user_id, conversation)
    _put(stub, metadata, thread, "0001")

    stub.DeleteCheckpointThread(chat_pb2.DeleteCheckpointThreadRequest(thread_id=thread),
                                metadata=metadata)
    assert not stub.GetCheckpoint(chat_pb2.GetCheckpointRequest(thread_id=thread),
                                  metadata=metadata).found

    other = make_user("fourth_user", "correct-horse")
    theirs = thread_id_for(other, db.create_conversation(other, "T")["id"])
    with pytest.raises(grpc.RpcError) as error:
        stub.DeleteCheckpointThread(chat_pb2.DeleteCheckpointThreadRequest(thread_id=theirs),
                                    metadata=metadata)
    assert error.value.code() == grpc.StatusCode.NOT_FOUND


@pytest.mark.parametrize("mode", ["message", "edit", "regenerate"])
def test_get_turn_context_matches_prepare_turn(grpc_runtime, mode):
    import json
    from backend.chat import chat_service

    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    db.save_conversation(user_id, conversation, "first question", "first answer", "r1")
    rows = db.get_conversation_messages(user_id, conversation)
    request = chat_pb2.ChatTurnRequest(
        conversation_id=conversation, mode=mode, request_id="r2",
        message="new words" if mode != "regenerate" else "",
        message_id=rows[0]["id"] if mode == "edit" else 0,
        assistant_message_id=rows[1]["id"] if mode == "regenerate" else 0,
    )

    got = stub.GetTurnContext(request, metadata=metadata)
    (revision, message, history, replace_id, anchor, create_anchor, seed,
     images) = chat_service._prepare_turn(request, user_id, mode)

    assert got.revision == revision and got.message == message
    assert json.loads(got.history_json) == history
    assert got.replace_assistant_id == (replace_id or 0)
    assert (got.anchor, got.create_anchor, got.seed) == (anchor, create_anchor, seed)
    assert [(a.id, a.mime) for a in got.attachments] == [(i["id"], i["mime"]) for i in images]


def test_get_turn_context_refuses_another_users_chat(grpc_runtime):
    _, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    other = make_user("fifth_user", "correct-horse")
    theirs = db.create_conversation(other, "Theirs")["id"]
    with pytest.raises(grpc.RpcError) as error:
        stub.GetTurnContext(chat_pb2.ChatTurnRequest(conversation_id=theirs, message="hi",
                                                     request_id="r"), metadata=metadata)
    assert error.value.code() == grpc.StatusCode.NOT_FOUND


def _replies(user_id, conversation):
    return [(m["role"], m["content"]) for m in db.get_conversation_messages(user_id, conversation)]


def test_save_turn_is_atomic_and_idempotent(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    request = chat_pb2.SaveTurnRequest(conversation_id=conversation, mode="message",
                                       request_id="r1", message="question", reply="answer")
    first = stub.SaveTurn(request, metadata=metadata)
    again = stub.SaveTurn(request, metadata=metadata)
    assert first.outcome == "saved" and again.outcome == "saved"
    assert _replies(user_id, conversation) == [("user", "question"), ("assistant", "answer")]


def test_save_turn_regenerate_replaces_the_reply(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    db.save_conversation(user_id, conversation, "question", "old", "r1")
    reply_id = db.get_conversation_messages(user_id, conversation)[1]["id"]
    stub.SaveTurn(chat_pb2.SaveTurnRequest(
        conversation_id=conversation, mode="regenerate", request_id="r2", reply="new",
        assistant_message_id=reply_id, replace_assistant_id=reply_id), metadata=metadata)
    assert _replies(user_id, conversation) == [("user", "question"), ("assistant", "new")]


def test_save_turn_respects_a_stop_claim(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    unclaimed = stub.SaveTurn(chat_pb2.SaveTurnRequest(
        conversation_id=conversation, mode="message", request_id="r0", message="q",
        reply="part", stopped=True), metadata=metadata)
    assert unclaimed.outcome == "not_claimed"
    assert _replies(user_id, conversation) == []

    assert db.claim_stop(user_id, conversation, "r1") == "claimed"
    with pytest.raises(grpc.RpcError) as error:
        stub.SaveTurn(chat_pb2.SaveTurnRequest(
            conversation_id=conversation, mode="message", request_id="r1", message="q",
            reply="part and more"), metadata=metadata)
    assert error.value.code() == grpc.StatusCode.ABORTED
    stopped = stub.SaveTurn(chat_pb2.SaveTurnRequest(
        conversation_id=conversation, mode="message", request_id="r1", message="q",
        reply="part", stopped=True), metadata=metadata)
    assert stopped.outcome == "saved"
    assert _replies(user_id, conversation) == [("user", "q"), ("assistant", "part")]


def test_save_turn_refuses_bad_change_cards(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    with pytest.raises(grpc.RpcError) as error:
        stub.SaveTurn(chat_pb2.SaveTurnRequest(
            conversation_id=conversation, mode="message", request_id="r1", message="q",
            reply="a", change_cards_json="{}"), metadata=metadata)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_delete_checkpoint_thread_takes_the_proposal_lock(grpc_runtime, monkeypatch):
    from backend.chat import record_proposals

    calls = []

    async def fake(user_id, conversation_id):
        calls.append((user_id, conversation_id))

    monkeypatch.setattr(record_proposals, "forget_thread", fake)
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    stub.DeleteCheckpointThread(chat_pb2.DeleteCheckpointThreadRequest(
        thread_id=thread_id_for(user_id, conversation)), metadata=metadata)
    assert calls == [(user_id, conversation)]


# --- A turn that never finished leaves no cards (the web app may die mid-turn).

def _park_card(user_id, conversation):
    from tests import proposal_testing

    return proposal_testing.tracker(user_id, conversation, "create", {
        "category": "food", "event_date": "2026-12-10", "note": "",
        "amounts": [{"unit": "money", "amount_x100": 45000}]})


def _cards(stub, metadata, conversation):
    """The cards the web app would list, reading markers and graph state over
    chat's RPCs (GetTurnMarker, the checkpoint RPCs)."""
    import asyncio

    from backend.orchestrator import proposals
    from backend.orchestrator.grpc_session import Identity

    user_id = int(dict(metadata)["x-user-id"])
    proposals.use(proposals.ChatBackend(stub))
    try:
        return asyncio.run(proposals.list_pending(Identity(user_id, "UTC"), conversation))
    finally:
        from tests.proposals_local import LocalBackend
        proposals.use(LocalBackend())


def _begin(stub, metadata, conversation, request_id):
    return stub.GetTurnContext(chat_pb2.ChatTurnRequest(
        conversation_id=conversation, message="spent 450 on food", request_id=request_id),
        metadata=metadata)


def test_restart_mid_turn_leaves_no_half_saved_turn(grpc_runtime, monkeypatch):
    from backend.orchestrator import proposals as record_proposals

    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    _begin(stub, metadata, conversation, "dies")
    _park_card(user_id, conversation)  # the turn parked a card, then the web app died

    assert _cards(stub, metadata, conversation) == []  # never shown while unsaved
    assert _replies(user_id, conversation) == []
    later = record_proposals.time.time() + record_proposals.TURN_MARKER_STALE_SECONDS + 1
    with monkeypatch.context() as patched:  # the marker outlived any turn
        patched.setattr(record_proposals.time, "time", lambda: later)
        assert _cards(stub, metadata, conversation) == []
    from tests import proposal_testing
    assert proposal_testing.pending(user_id, conversation) == []  # the thread was dropped


def test_the_next_turn_drops_the_cards_of_a_turn_that_died(grpc_runtime):
    from tests import proposal_testing

    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    _begin(stub, metadata, conversation, "dies")
    _park_card(user_id, conversation)
    _begin(stub, metadata, conversation, "next")
    assert proposal_testing.pending(user_id, conversation) == []


def test_cards_of_a_saved_turn_show(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    _begin(stub, metadata, conversation, "ok")
    _park_card(user_id, conversation)
    stub.SaveTurn(chat_pb2.SaveTurnRequest(conversation_id=conversation, mode="message",
                                           request_id="ok", message="spent 450 on food",
                                           reply="Draft ready."), metadata=metadata)
    assert len(_cards(stub, metadata, conversation)) == 1


def test_end_turn_clears_the_marker_and_may_drop_the_thread(grpc_runtime):
    from tests import proposal_testing

    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    _park_card(user_id, conversation)  # an earlier, saved turn's card
    _begin(stub, metadata, conversation, "fails-early")
    stub.EndTurn(chat_pb2.EndTurnRequest(conversation_id=conversation,
                                         request_id="fails-early", forget=False),
                 metadata=metadata)
    assert len(_cards(stub, metadata, conversation)) == 1  # kept: the graph never ran
    _begin(stub, metadata, conversation, "fails-late")
    stub.EndTurn(chat_pb2.EndTurnRequest(conversation_id=conversation,
                                         request_id="fails-late", forget=True),
                 metadata=metadata)
    assert proposal_testing.pending(user_id, conversation) == []


def test_get_turn_marker_reports_the_running_turn(grpc_runtime):
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    conversation = db.create_conversation(user_id, "Chat")["id"]
    empty = stub.GetTurnMarker(chat_pb2.GetTurnMarkerRequest(conversation_id=conversation),
                               metadata=metadata)
    assert empty.request_id == ""
    _begin(stub, metadata, conversation, "running")
    found = stub.GetTurnMarker(chat_pb2.GetTurnMarkerRequest(conversation_id=conversation),
                               metadata=metadata)
    assert found.request_id == "running" and found.started_at > 0 and found.kind == ""
