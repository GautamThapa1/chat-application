"""A stopped edit or regeneration is kept as a draft, outside the conversation."""

import sqlite3
import threading

import pytest

from backend.chat.grpc_test_support import make_user
from backend.generated import chat_pb2
from backend.chat import db
from backend.chat.grpc_test_support import call_async
from backend.chat.test_chat_stream import _Context, _GeminiClient, _chunk, _request, chat_setup  # noqa: F401

MODES = ["edit", "regenerate"]


@pytest.fixture
def chat(chat_setup, monkeypatch):  # noqa: F811
    user_id, token, conversation_id, handler_for = chat_setup
    db.save_conversation(user_id, conversation_id, "Question", "Old answer", "seed-1")
    db.save_conversation(user_id, conversation_id, "Later", "Later answer", "seed-2")
    return user_id, token, conversation_id, handler_for


def history(user_id, cid):
    return db.get_conversation_messages(user_id, cid)


def target_of(user_id, cid, mode):
    return history(user_id, cid)[0 if mode == "edit" else 1]["id"]


def draft_args(user_id, cid, mode, **changes):
    args = {
        "user_id": user_id, "conversation_id": cid, "mode": mode,
        "target_message_id": target_of(user_id, cid, mode),
        "content": "Partial", "prompt": "Edited" if mode == "edit" else "",
        "request_id": "stop-1", "revision": db.conversation_revision(user_id, cid),
    }
    return {**args, **changes}


def complete(args, text="Full reply"):
    """What the service does when the same reply finishes."""
    if args["mode"] == "edit":
        return db.replace_edited_turn(
            args["user_id"], args["conversation_id"], args["target_message_id"],
            args["prompt"], text, args["request_id"])
    return db.replace_assistant_response(
        args["user_id"], args["conversation_id"], args["target_message_id"],
        text, args["request_id"])


def drafts(user_id, cid):
    return db.list_stopped_drafts(user_id, cid)


@pytest.mark.parametrize("mode", MODES)
def test_a_draft_is_saved_and_history_is_untouched(chat, mode):
    user_id, _, cid, _ = chat
    before = history(user_id, cid)
    args = draft_args(user_id, cid, mode)

    assert db.save_stopped_draft(**args) == "saved"

    assert history(user_id, cid) == before
    [draft] = drafts(user_id, cid)
    assert (draft["mode"], draft["target_message_id"], draft["prompt"], draft["content"]) == (
        mode, args["target_message_id"], args["prompt"], "Partial")


@pytest.mark.parametrize("mode", MODES)
def test_a_retry_stores_one_draft(chat, mode):
    user_id, _, cid, _ = chat
    args = draft_args(user_id, cid, mode)

    assert db.save_stopped_draft(**args) == "saved"
    assert db.save_stopped_draft(**{**args, "content": "Different"}) == "saved"

    assert [d["content"] for d in drafts(user_id, cid)] == ["Partial"]


def test_a_retry_after_discard_does_not_bring_the_draft_back(chat):
    user_id, _, cid, _ = chat
    args = draft_args(user_id, cid, "regenerate")
    db.save_stopped_draft(**args)
    assert db.delete_stopped_draft(user_id, cid, drafts(user_id, cid)[0]["draft_id"])

    assert db.save_stopped_draft(**args) == "saved"

    assert drafts(user_id, cid) == []


def test_the_newest_draft_for_a_message_wins_and_an_old_retry_cannot_return(chat):
    user_id, _, cid, _ = chat
    first = draft_args(user_id, cid, "regenerate")
    second = {**first, "request_id": "stop-2", "content": "Newer"}
    db.save_stopped_draft(**first)
    db.save_stopped_draft(**second)
    db.save_stopped_draft(**first)

    assert [d["content"] for d in drafts(user_id, cid)] == ["Newer"]


@pytest.mark.parametrize("mode", MODES)
def test_completion_first_means_no_draft(chat, mode):
    user_id, _, cid, _ = chat
    args = draft_args(user_id, cid, mode)
    assert complete(args)

    assert db.save_stopped_draft(**args) == "already_completed"

    assert drafts(user_id, cid) == []
    assert history(user_id, cid)[-1]["content"] == "Full reply"


@pytest.mark.parametrize("mode", MODES)
def test_draft_first_means_the_late_completion_changes_nothing(chat, mode):
    user_id, _, cid, _ = chat
    before = history(user_id, cid)
    args = draft_args(user_id, cid, mode)
    db.save_stopped_draft(**args)

    with pytest.raises(db.ReplyStopped):
        complete(args)

    assert history(user_id, cid) == before
    assert len(drafts(user_id, cid)) == 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("attempt", range(5))
def test_simultaneous_stop_and_completion_have_one_winner(chat, mode, attempt):
    user_id, _, cid, _ = chat
    before = history(user_id, cid)
    args = draft_args(user_id, cid, mode)
    start = threading.Barrier(2)
    results = {}

    def run(name, function):
        start.wait()
        try:
            results[name] = function()
        except Exception as exc:
            results[name] = exc

    threads = [
        threading.Thread(target=run, args=("stop", lambda: db.save_stopped_draft(**args))),
        threading.Thread(target=run, args=("done", lambda: complete(args))),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    if results["stop"] == "saved":
        assert isinstance(results["done"], db.ReplyStopped)
        assert history(user_id, cid) == before
        assert len(drafts(user_id, cid)) == 1
    else:
        assert results == {"stop": "already_completed", "done": True}
        assert drafts(user_id, cid) == []


@pytest.mark.parametrize("mode", MODES)
def test_a_late_save_after_the_chat_changed_is_stale(chat, mode):
    user_id, _, cid, _ = chat
    late = draft_args(user_id, cid, mode)
    assert complete({**late, "request_id": "newer"}, "Newer answer")

    assert db.save_stopped_draft(**late) == "stale"

    assert drafts(user_id, cid) == []


@pytest.mark.parametrize("changes", [
    {"target_message_id": 999_999},
    {"mode": "edit"},  # the target is an assistant message
])
def test_a_wrong_target_saves_nothing(chat, changes):
    user_id, _, cid, _ = chat
    args = {**draft_args(user_id, cid, "regenerate"), **changes}

    assert db.save_stopped_draft(**args) == "stale"
    assert drafts(user_id, cid) == []


def test_a_failed_save_leaves_nothing_and_can_be_retried(chat, monkeypatch):
    user_id, _, cid, _ = chat
    args = draft_args(user_id, cid, "regenerate")
    real = db._claim_draft_request

    def fail(*a):
        raise sqlite3.OperationalError("injected")

    monkeypatch.setattr(db, "_claim_draft_request", fail)
    with pytest.raises(sqlite3.OperationalError):
        db.save_stopped_draft(**args)
    assert drafts(user_id, cid) == []

    monkeypatch.setattr(db, "_claim_draft_request", real)
    assert db.save_stopped_draft(**args) == "saved"
    assert len(drafts(user_id, cid)) == 1


def test_another_user_cannot_save_read_or_delete(chat):
    user_id, _, cid, _ = chat
    other = make_user("someone_else", "correct-horse")
    args = draft_args(user_id, cid, "regenerate")
    with pytest.raises(db.ConversationNotFound):
        db.save_stopped_draft(**{**args, "user_id": other})
    db.save_stopped_draft(**args)
    draft_id = drafts(user_id, cid)[0]["draft_id"]

    assert db.list_stopped_drafts(other, cid) == []
    assert not db.delete_stopped_draft(other, cid, draft_id)
    assert len(drafts(user_id, cid)) == 1


@pytest.mark.parametrize("mode", MODES)
def test_drafts_stay_out_of_history_search_indexing_and_ai_context(chat, mode):
    user_id, token, cid, handler_for = chat
    db.save_stopped_draft(**draft_args(
        user_id, cid, mode, content="zebracorn reply",
        prompt="zebracorn prompt" if mode == "edit" else ""))

    assert "zebracorn" not in str(history(user_id, cid))
    assert db.search_conversation_titles(user_id, "zebracorn") == []

    client = _GeminiClient([_chunk("Next")])
    list(handler_for(client).unary_stream(
        _request(cid, message="Next question", request_id="next"), _Context(token)))
    assert "zebracorn" not in str(client.models.inputs)


@pytest.mark.parametrize("change", ["regenerate", "edit_earlier", "delete_chat"])
def test_drafts_are_removed_when_their_message_changes(chat, change):
    user_id, _, cid, _ = chat
    args = draft_args(user_id, cid, "regenerate")
    db.save_stopped_draft(**args)

    if change == "regenerate":
        complete({**args, "request_id": "newer"})
    elif change == "edit_earlier":
        db.replace_edited_turn(
            user_id, cid, target_of(user_id, cid, "edit"), "New", "Reply", "newer")
    else:
        db.delete_conversation(user_id, cid)

    assert drafts(user_id, cid) == []


def test_an_edit_draft_is_removed_when_that_message_is_edited(chat):
    user_id, _, cid, _ = chat
    args = draft_args(user_id, cid, "edit")
    db.save_stopped_draft(**args)

    complete({**args, "request_id": "newer"})

    assert drafts(user_id, cid) == []


def test_an_existing_database_gains_the_new_schema(chat):
    user_id, _, cid, _ = chat
    conn = db.get_connection()
    with conn:
        conn.execute("DROP TABLE stopped_drafts")
        conn.execute("ALTER TABLE conversation_response_requests DROP COLUMN kind")
    conn.close()

    db.init_db()

    assert db.save_stopped_draft(**draft_args(user_id, cid, "regenerate")) == "saved"
    # Requests recorded before the upgrade still count as completed replies.
    assert db.save_stopped_draft(**draft_args(
        user_id, cid, "regenerate", request_id="seed-1")) == "already_completed"


# ---- service RPCs --------------------------------------------------------- #
@pytest.mark.parametrize("mode", MODES)
def test_stream_announces_the_revision_the_draft_save_needs(chat, mode):
    user_id, token, cid, handler_for = chat
    revision = db.conversation_revision(user_id, cid)
    context = _Context(token)
    target = target_of(user_id, cid, mode)
    events = handler_for(_GeminiClient([_chunk("Partial")])).unary_stream(
        _request(cid, request_id="r", mode=mode,
                 message_id=target if mode == "edit" else 0,
                 assistant_message_id=target if mode == "regenerate" else 0),
        context)

    assert next(events).started.revision == revision


@pytest.mark.parametrize("mode", MODES)
def test_stream_ends_quietly_if_a_draft_claimed_the_request_first(chat, mode):
    user_id, token, cid, handler_for = chat
    before = history(user_id, cid)
    args = draft_args(user_id, cid, mode)
    events = handler_for(_GeminiClient([_chunk("Full reply")])).unary_stream(
        _request(cid, message="Edited", request_id=args["request_id"], mode=mode,
                 message_id=args["target_message_id"] if mode == "edit" else 0,
                 assistant_message_id=args["target_message_id"] if mode == "regenerate" else 0),
        _Context(token))
    next(events)
    next(events)
    db.save_stopped_draft(**args)

    assert list(events) == []  # neither "completed" nor "error"
    assert history(user_id, cid) == before


def rpc_request(user_id, cid, **changes):
    args = {**draft_args(user_id, cid, "regenerate"), **changes}
    del args["user_id"]
    return chat_pb2.SaveStoppedDraftRequest(**args)


class _Abort(Exception):
    pass


class _Ctx:
    async def abort(self, code, details):
        raise _Abort(code.name, details)


def call(user_id, method, request):
    from backend import internal_auth
    from backend.chat.chat_service import ChatServicer

    token = internal_auth._current_user.set(user_id)
    try:
        return call_async(getattr(ChatServicer(), method), request, _Ctx())
    finally:
        internal_auth._current_user.reset(token)


def test_rpcs_save_list_and_delete_a_draft(chat):
    user_id, _, cid, _ = chat
    saved = call(user_id, "SaveStoppedDraft", rpc_request(user_id, cid))
    assert saved.outcome == "saved"

    loaded = call(user_id, "GetConversation",
                  chat_pb2.GetConversationRequest(conversation_id=cid))
    assert [d.content for d in loaded.drafts] == ["Partial"]
    assert [m.content for m in loaded.messages][-1] == "Later answer"

    request = chat_pb2.DeleteStoppedDraftRequest(
        conversation_id=cid, draft_id=loaded.drafts[0].draft_id)
    call(user_id, "DeleteStoppedDraft", request)
    with pytest.raises(_Abort, match="NOT_FOUND"):
        call(user_id, "DeleteStoppedDraft", request)


@pytest.mark.parametrize("changes", [
    {"content": "  "}, {"request_id": ""}, {"mode": "message"},
    {"mode": "edit", "prompt": " "}, {"revision": ""},
])
def test_rpc_rejects_invalid_drafts(chat, changes):
    user_id, _, cid, _ = chat
    with pytest.raises(_Abort, match="INVALID_ARGUMENT"):
        call(user_id, "SaveStoppedDraft", rpc_request(user_id, cid, **changes))
    assert drafts(user_id, cid) == []


def test_claimed_stop_blocks_regenerate_and_edit(chat):
    user_id, _, cid, _ = chat
    for mode in MODES:
        args = draft_args(user_id, cid, mode, request_id=f"claim-{mode}")
        assert db.claim_stop(user_id, cid, args["request_id"]) == "claimed"
        with pytest.raises(db.ReplyStopped):
            complete(args)
        assert db.save_stopped_draft(**args) == "saved"
