"""HTTP API for the sidebar's books list (behind RECORDS_BOOKS_ENABLED, which
only records reads). Editing or deleting a book, with the version it was
listed with, is the user's own action over an
authenticated route the model cannot reach."""

from fastapi import APIRouter, Path, Query, Request
from pydantic import BaseModel, Field

from backend.generated import records_pb2
from backend.orchestrator import records

router = APIRouter(prefix="/api", tags=["books"])


class BookFields(BaseModel):
    """A book as the user edits it; records checks it again (no future date)."""
    title: str = Field(min_length=1, max_length=200)
    author: str = Field(default="", max_length=120)  # records' MAX_AUTHOR_CHARS
    finished_on: str = Field(min_length=10, max_length=10)
    rating: int = Field(default=0, ge=0, le=5)


class BookEdit(BaseModel):
    fields: BookFields
    version: str = Field(min_length=1, max_length=200)


def _book(book) -> dict:
    fields = book.fields
    return {"id": book.id, "title": fields.title, "author": fields.author,
            "finished_on": fields.finished_on, "rating": fields.rating,
            "version": book.version}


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


@router.put("/books/{book_id}")
async def update_book(body: BookEdit, request: Request, book_id: int = Path(gt=0)):
    """A stale version is 409 (FAILED_PRECONDITION), as for journal and trackers."""
    book = await records.call(request, "UpdateBook", records_pb2.UpdateBookRequest(
        id=book_id, version=body.version, key=records.write_key(),
        fields=records_pb2.BookFields(**body.fields.model_dump())))
    return _book(book)


@router.delete("/books/{book_id}")
async def delete_book(request: Request, book_id: int = Path(gt=0),
                      version: str = Query(min_length=1, max_length=200)):
    await records.call(request, "DeleteBook", records_pb2.DeleteBookRequest(
        id=book_id, version=version, key=records.write_key()))
    return {"deleted": book_id}
