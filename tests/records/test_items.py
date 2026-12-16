"""Notes and memories in records (plan 2b, task 1): store rules and RPCs."""

import json

import grpc
import pytest

from backend.generated import records_pb2
from backend.records import items, search, store
from tests.records.conftest import code_of

USER, OTHER = 7, 8
DIMS = 768


def save(kind="note", user=USER, title="Boiler", content="service in May", key=None):
    save.n = getattr(save, "n", 0) + 1
    return items.save(kind, user, title, content, key or f"k{save.n}")


@pytest.mark.parametrize("kind", ["note", "memory"])
def test_save_update_delete_round_trip_per_kind(records_db, kind):
    item = save(kind)
    assert item["title"] == "Boiler" and item["id"] > 0
    assert items.get(kind, USER, item["id"])["content"] == "service in May"
    assert items.get(kind, OTHER, item["id"]) is None
    other_kind = "memory" if kind == "note" else "note"
    assert items.get(other_kind, USER, item["id"]) is None

    updated = items.update(kind, USER, item["id"], "Boiler", "service in June", "u1")
    assert updated["found"] and updated["before"] == {"title": "Boiler",
                                                      "content": "service in May"}
    assert items.delete(kind, USER, item["id"], "d1") == {"success": True}
    assert items.get(kind, USER, item["id"]) is None
    assert items.delete(kind, USER, item["id"], "d2") == {"success": False}


def test_update_with_stale_expected_is_refused(records_db):
    item = save()
    items.update("note", USER, item["id"], "Boiler", "changed by the user", "u1")
    with pytest.raises(store.StaleVersion):
        items.update("note", USER, item["id"], "Boiler", "service in May", "undo",
                     expected={"title": "Boiler", "content": "what the reply wrote"})


def test_retried_key_returns_first_answer_and_refuses_other_arguments(records_db):
    first = save(key="same")
    assert save(key="same") == first
    assert items.list_page("note", USER)[1] == 1
    with pytest.raises(items.IdempotencyConflict):
        save(key="same", title="Other")


def test_clear_deletes_only_that_kind_and_user(records_db):
    save("note"), save("note"), save("memory"), save("note", user=OTHER)
    assert items.clear("note", USER, "c1") == {"deleted_count": 2}
    assert items.list_page("note", USER)[1] == 0
    assert items.list_page("memory", USER)[1] == 1
    assert items.list_page("note", OTHER)[1] == 1


def test_search_is_hybrid_and_user_scoped(records_db):
    boiler = save(title="Boiler", content="service in May")
    save(title="Car", content="tyres")
    save(user=OTHER, title="Boiler", content="theirs")
    assert [n["title"] for n in items.search("note", USER, "boiler")] == ["Boiler"]
    vector = [0.25] * DIMS
    items.store_embedding("note", USER, boiler["id"], vector, "m",
                          search.content_hash("Boiler", "service in May"))
    found = items.search("note", USER, "unrelated words", query_vector=vector, model="m")
    assert [n["id"] for n in found] == [boiler["id"]]
    with pytest.raises(store.InvalidInput):
        items.search("memory", USER, " ")  # memories refuse a blank search


def test_embedding_job_claim_store_fail(records_db):
    note = save()
    jobs = items.claim_jobs(10, "w1")
    assert [(j["id"], j["user_id"], j["kind"]) for j in jobs] == [(note["id"], USER, "note")]
    assert not items.store_embedding("note", OTHER, note["id"], [0.1] * DIMS, "m",
                                     search.content_hash("Boiler", "service in May"))
    other = save(title="Later")
    items.claim_jobs(10, "w1")
    items.record_failure(other["id"], "TimeoutError")
    assert items.store_embedding("note", USER, note["id"], [0.1] * DIMS, "m",
                                 search.content_hash("Boiler", "service in May"))
    assert items.claim_jobs(10, "w2") == []  # one indexed, one waiting for its retry


def test_delete_blanks_text_in_stored_answers(records_db):
    item = save(key="kept")
    items.update("note", USER, item["id"], "Boiler", "secret new text", "upd")
    items.delete("note", USER, item["id"], "del")
    for key in ("kept", "upd"):
        answer = items.stored_answer(USER, key)
        assert "service in May" not in json.dumps(answer)
        assert "secret new text" not in json.dumps(answer)


def test_rpcs_map_errors_and_scope_by_identity(run_records):
    async def scenario(stub, meta):
        saved = await stub.SaveItem(records_pb2.SaveItemRequest(
            kind="note", title="Boiler", content="service", key="k1"), metadata=meta(USER))
        item = json.loads(saved.item_json)
        got = await stub.GetItem(records_pb2.ItemRef(kind="note", id=item["id"]),
                                 metadata=meta(USER))
        assert json.loads(got.item_json)["title"] == "Boiler"
        assert await code_of(stub.GetItem(records_pb2.ItemRef(kind="note", id=item["id"]),
                                          metadata=meta(OTHER))) == grpc.StatusCode.NOT_FOUND
        assert await code_of(stub.SaveItem(records_pb2.SaveItemRequest(
            kind="note", title="Other", content="x", key="k1"),
            metadata=meta(USER))) == grpc.StatusCode.ALREADY_EXISTS
        assert await code_of(stub.UpdateItem(records_pb2.UpdateItemRequest(
            kind="note", id=item["id"], title="B", content="c", key="u1",
            expected_json=json.dumps({"title": "x", "content": "y"})),
            metadata=meta(USER))) == grpc.StatusCode.FAILED_PRECONDITION
        assert await code_of(stub.SaveItem(records_pb2.SaveItemRequest(
            kind="journal", title="t", content="c", key="k9"),
            metadata=meta(USER))) == grpc.StatusCode.INVALID_ARGUMENT
        page = await stub.ListItems(records_pb2.ListItemsRequest(kind="note", limit=20),
                                    metadata=meta(USER))
        assert page.total_count == 1

    run_records(scenario)


def test_retry_answers_older_than_a_week_are_purged_at_startup(records_db):
    """Chat purged its retry rows; now records holds them (plan 2b), it must too."""
    from backend.records import store

    items.save("note", USER, "Old", "x", "old-key")
    store.write(USER, "old-journal-key", lambda conn: {"ok": True})
    items.save("note", USER, "New", "y", "new-key")
    conn = store.get_connection()
    with conn:
        conn.execute("UPDATE api_idempotency SET updated_at = 0 WHERE idempotency_key = 'old-key'")
        conn.execute("UPDATE idempotency_keys SET created_at = 0")
    conn.close()

    store.init_db()  # the service's start

    conn = store.get_connection()
    keys = [r[0] for r in conn.execute("SELECT idempotency_key FROM api_idempotency")]
    left = conn.execute("SELECT COUNT(*) FROM idempotency_keys").fetchone()[0]
    conn.close()
    assert keys == ["new-key"] and left == 0
