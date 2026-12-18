"""The web app's calls to records for journal entries, tracker records and
books (records.proto): the LLM library's records port and card answers (plan
2b, moved from chat's records_client).

Synchronous: tools, question nodes and saves call it from worker threads.
Each call carries the internal token and the user, whose timezone comes from
the turn or card answer running in this context (llm_ports.turn_identity); a
call for any other user is refused. Answers are plain dicts; errors:
INVALID_ARGUMENT -> ports.InvalidInput, FAILED_PRECONDITION -> StaleVersion,
NOT_FOUND -> RecordNotFound, anything else -> ports.RecordsUnavailable.
"""

from __future__ import annotations

from datetime import date

import grpc

from backend.generated import records_pb2
from backend.llm import ports
from backend.orchestrator.grpc_session import internal_metadata

DEFAULT_TARGET = "127.0.0.1:50052"
TIMEOUT_SECONDS = 10
EDITABLE = ("title", "content", "event_date", "category", "tags")


class RecordNotFound(LookupError):
    """No such entry or record for this user."""


class StaleVersion(Exception):
    """It changed since it was read (FAILED_PRECONDITION)."""


def _metadata(user_id: int | None) -> tuple:
    from backend.orchestrator.llm_ports import current_identity

    if user_id is None:
        return internal_metadata()
    who = current_identity()
    if who is None or who.user_id != int(user_id):
        raise PermissionError("A records call named another user.")
    return internal_metadata(who.user_id, who.timezone)


def _day(value: date | None) -> str:
    return value.isoformat() if value else ""


def _entry(entry) -> dict:
    fields = entry.fields
    return {"id": entry.id, "title": fields.title, "content": fields.content,
            "event_date": fields.event_date, "category": fields.category,
            "tags": list(fields.tags), "version": entry.version,
            "conversation_id": entry.conversation_id or None, "created_at": entry.created_at}


def _journal_fields(fields: dict) -> records_pb2.JournalFields:
    return records_pb2.JournalFields(**{name: fields[name] for name in EDITABLE})


def _amounts(items) -> list[dict]:
    return [{"unit": a.unit, "amount_x100": a.amount_x100} for a in items]


def _record(record) -> dict:
    fields = record.fields
    return {"record_id": record.record_id, "category": fields.category,
            "event_date": fields.event_date, "note": fields.note,
            "amounts": _amounts(fields.amounts), "version": record.version,
            "conversation_id": record.conversation_id or None,
            "source_hash": record.source_hash, "created_at": record.created_at}


def _tracker_fields(fields: dict) -> records_pb2.TrackerFields:
    return records_pb2.TrackerFields(
        category=fields["category"], event_date=fields["event_date"],
        note=fields.get("note", ""),
        amounts=[records_pb2.TrackerAmount(unit=a["unit"], amount_x100=a["amount_x100"])
                 for a in fields["amounts"]])


def _book(book) -> dict:
    fields = book.fields
    return {"id": book.id, "title": fields.title, "author": fields.author,
            "finished_on": fields.finished_on, "rating": fields.rating,
            "conversation_id": book.conversation_id or None, "created_at": book.created_at,
            "version": book.version}


class RecordsClient:
    def __init__(self, stub):
        self._stub = stub

    def _call(self, method: str, request, user_id: int | None):
        try:
            return getattr(self._stub, method)(
                request, metadata=_metadata(user_id), timeout=TIMEOUT_SECONDS)
        except grpc.RpcError as exc:
            code = exc.code() if callable(getattr(exc, "code", None)) else None
            details = exc.details() if callable(getattr(exc, "details", None)) else ""
            if code == grpc.StatusCode.INVALID_ARGUMENT:
                raise ports.InvalidInput(details) from None
            if code == grpc.StatusCode.FAILED_PRECONDITION:
                raise StaleVersion(details) from None
            if code == grpc.StatusCode.NOT_FOUND:
                raise RecordNotFound(details) from None
            raise ports.RecordsUnavailable from None

    def normalize(self, user_id: int, type_name: str, action: str, fields: dict,
                  source_text: str) -> dict:
        import json

        return json.loads(self._call("Normalize", records_pb2.NormalizeRequest(
            type=type_name, action=action, fields_json=json.dumps(fields),
            source_text=source_text or ""), user_id).fields_json)

    # ---- Books ------------------------------------------------------------
    def books_enabled(self, user_id: int) -> bool:
        found = self._call("ListRecordTypes", records_pb2.Empty(), user_id)
        return any(t.name == "book" for t in found.types)

    def book_create(self, user_id: int, fields: dict, key: str,
                    conversation_id: int | None = None, source_hash: str = "") -> dict:
        return _book(self._call("CreateBook", records_pb2.CreateBookRequest(
            fields=records_pb2.BookFields(**fields), key=key,
            conversation_id=conversation_id or 0, source_hash=source_hash), user_id))

    def book_list(self, user_id: int, start: date | None = None, end: date | None = None,
                  limit: int = 100, offset: int = 0) -> tuple[list[dict], int]:
        found = self._call("ListBooks", records_pb2.ListBooksRequest(
            start=_day(start), end=_day(end), limit=limit, offset=offset), user_id)
        return [_book(b) for b in found.books], found.total

    def book_get(self, user_id: int, book_id: int) -> dict | None:
        try:
            return _book(self._call("GetBook", records_pb2.GetBookRequest(id=book_id), user_id))
        except RecordNotFound:
            return None

    def book_update(self, user_id: int, book_id: int, fields: dict, version: str,
                    key: str) -> dict:
        return _book(self._call("UpdateBook", records_pb2.UpdateBookRequest(
            id=book_id, fields=records_pb2.BookFields(**fields), version=version, key=key),
            user_id))

    def book_delete(self, user_id: int, book_id: int, version: str, key: str) -> None:
        self._call("DeleteBook", records_pb2.DeleteBookRequest(
            id=book_id, version=version, key=key), user_id)

    # ---- Journal ----------------------------------------------------------
    def journal_create(self, user_id: int, fields: dict, key: str,
                       conversation_id: int | None = None, source_hash: str = "") -> dict:
        return _entry(self._call("CreateJournalEntry", records_pb2.CreateJournalEntryRequest(
            fields=_journal_fields(fields), key=key, conversation_id=conversation_id or 0,
            source_hash=source_hash), user_id))

    def saved_from_message(self, user_id: int, type_name: str, conversation_id: int,
                           source_hash: str) -> list[int]:
        return list(self._call("SavedFromMessage", records_pb2.SavedFromMessageRequest(
            type=type_name, conversation_id=conversation_id, source_hash=source_hash),
            user_id).ids)

    def journal_get(self, user_id: int, ids: list[int]) -> list[dict]:
        if not ids:
            return []
        found = self._call("GetJournalEntries",
                           records_pb2.GetJournalEntriesRequest(ids=list(ids)), user_id)
        return [_entry(e) for e in found.entries]

    def news_search(self, user_id: int, query: str, vector: list[float] | None, model: str,
                    days: int, limit: int, latest: bool = False) -> list[dict]:
        found = self._call("SearchNews", records_pb2.SearchNewsRequest(
            query=query, vector=vector or [], model=model or "", days=days, limit=limit,
            latest=latest), user_id)
        return [{"article_id": r.article_id, "source": r.source, "url": r.url,
                 "title": r.title, "text": r.text, "published_at": r.published_at,
                 "score": r.score} for r in found.results]

    def journal_search(self, user_id: int, start: date | None, end: date | None,
                       category: str = "", topic: str = "",
                       vector: list[float] | None = None, model: str = "") -> list[int]:
        return list(self._call("SearchJournal", records_pb2.SearchJournalRequest(
            start=_day(start), end=_day(end), category=category or "", topic=topic or "",
            topic_vector=vector or [], model=model or ""), user_id).ids)

    def journal_page(self, user_id: int, limit: int = 20,
                     offset: int = 0) -> tuple[list[dict], int]:
        found = self._call("ListJournalEntries",
                           records_pb2.Page(limit=limit, offset=offset), user_id)
        return [_entry(e) for e in found.entries], found.total

    def journal_update(self, user_id: int, entry_id: int, fields: dict, version: str,
                       key: str) -> dict:
        return _entry(self._call("UpdateJournalEntry", records_pb2.UpdateJournalEntryRequest(
            id=entry_id, fields=_journal_fields(fields), version=version, key=key), user_id))

    def journal_delete(self, user_id: int, entry_id: int, version: str, key: str) -> None:
        self._call("DeleteJournalEntry",
                   records_pb2.DeleteRequest(id=entry_id, version=version, key=key), user_id)

    def journal_clear(self, user_id: int, key: str) -> int:
        return self._call("ClearJournal", records_pb2.ClearRequest(key=key), user_id).count

    def journal_upsert_vector(self, user_id: int, entry_id: int, content_hash: str,
                              model: str, vector: list[float]) -> bool:
        return self._call("UpsertJournalVector", records_pb2.UpsertJournalVectorRequest(
            entry_id=entry_id, content_hash=content_hash, model=model, vector=vector),
            user_id).stored

    def journal_vectors_needed(self, model: str, limit: int = 20) -> list[dict]:
        found = self._call("JournalVectorsNeeded",
                           records_pb2.VectorsNeededRequest(model=model, limit=limit), None)
        return [{"user_id": j.user_id, "entry_id": j.entry_id, "title": j.title,
                 "content": j.content, "content_hash": j.content_hash} for j in found.jobs]

    # ---- Trackers ---------------------------------------------------------
    def tracker_create(self, user_id: int, fields: dict, key: str,
                       conversation_id: int | None = None, source_hash: str = "") -> dict:
        return _record(self._call("CreateTrackerRecord", records_pb2.CreateTrackerRecordRequest(
            fields=_tracker_fields(fields), key=key, conversation_id=conversation_id or 0,
            source_hash=source_hash), user_id))

    def tracker_get(self, user_id: int, record_id: int) -> dict | None:
        found = self._call("GetTrackerRecord",
                           records_pb2.GetTrackerRecordRequest(record_id=record_id), user_id)
        return _record(found.records[0]) if found.records else None

    def tracker_list(self, user_id: int, start: date | None = None, end: date | None = None,
                     category: str = "", limit: int = 50,
                     offset: int = 0) -> tuple[list[dict], int]:
        found = self._call("ListTrackerRecords", records_pb2.ListTrackerRecordsRequest(
            start=_day(start), end=_day(end), category=category or "", limit=limit,
            offset=offset), user_id)
        return [_record(r) for r in found.records], found.total

    def tracker_recent(self, user_id: int, conversation_id: int, source_hash: str,
                       since: int) -> list[dict]:
        found = self._call("RecentTrackerRecords", records_pb2.RecentTrackerRecordsRequest(
            conversation_id=conversation_id, source_hash=source_hash, since=int(since)),
            user_id)
        return [_record(r) for r in found.records]

    def tracker_newest(self, user_id: int, conversation_id: int) -> dict | None:
        found = self._call("NewestTrackerRecord", records_pb2.NewestTrackerRecordRequest(
            conversation_id=conversation_id), user_id)
        return _record(found.records[0]) if found.records else None

    def tracker_totals(self, user_id: int, start: date | None, end: date | None,
                       category: str = "", unit: str = "") -> dict:
        found = self._call("TrackerTotals", records_pb2.TrackerTotalsRequest(
            start=_day(start), end=_day(end), category=category or "", unit=unit or ""),
            user_id)
        return {
            "by_unit": {a.unit: a.amount_x100 for a in found.by_unit},
            "by_category": {c.category: {"count": c.count,
                                         "by_unit": {a.unit: a.amount_x100 for a in c.by_unit}}
                            for c in found.by_category},
            "count": found.count,
            "records": [_record(r) for r in found.records],
        }

    def tracker_update(self, user_id: int, record_id: int, fields: dict, version: str,
                       key: str) -> dict:
        return _record(self._call("UpdateTrackerRecord", records_pb2.UpdateTrackerRecordRequest(
            record_id=record_id, fields=_tracker_fields(fields), version=version, key=key),
            user_id))

    def tracker_delete(self, user_id: int, record_id: int, version: str, key: str) -> None:
        self._call("DeleteTrackerRecord",
                   records_pb2.DeleteRequest(id=record_id, version=version, key=key), user_id)

    def tracker_clear(self, user_id: int, category: str, key: str) -> dict:
        done = self._call("ClearTrackerRecords",
                          records_pb2.ClearRequest(key=key, category=category or ""), user_id)
        return {"deleted_count": done.count, "category": done.category}


_client: RecordsClient | None = None


def client() -> RecordsClient:
    """The process's client: set at startup (main.py) or by tests."""
    if _client is None:
        raise RuntimeError("The records client is not set up.")
    return _client


def use(replacement: RecordsClient | None) -> None:
    global _client
    _client = replacement
