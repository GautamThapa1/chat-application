"""HTTP API for the sidebar's books list (behind RECORDS_BOOKS_ENABLED, which
only records reads). Deleting a book is the user's own action over an
authenticated route the model cannot reach."""

from fastapi import APIRouter, Path, Query, Request

from backend.generated import records_pb2
from backend.orchestrator import records

router = APIRouter(prefix="/api", tags=["books"])


def _book(book) -> dict:
    fields = book.fields
    return {"id": book.id, "title": fields.title, "author": fields.author,
            "finished_on": fields.finished_on, "rating": fields.rating}


@router.get("/books")
async def list_books(request: Request, limit: int = Query(20, ge=1, le=100),
                     offset: int = Query(0, ge=0)):
    """{"enabled": false} while books are switched off, so the sidebar hides them."""
    who = await records.identity(request)
    types = await records.call(request, "ListRecordTypes", records_pb2.Empty(), who)
    if not any(t.name == "book" for t in types.types):
        return {"enabled": False, "books": [], "total": 0}
    found = await records.call(request, "ListBooks",
                               records_pb2.ListBooksRequest(limit=limit, offset=offset), who)
    return {"enabled": True, "books": [_book(b) for b in found.books], "total": found.total}


@router.delete("/books/{book_id}")
async def delete_book(request: Request, book_id: int = Path(gt=0)):
    await records.call(request, "DeleteBook",
                       records_pb2.DeleteBookRequest(id=book_id, key=records.write_key()))
    return {"deleted": book_id}
