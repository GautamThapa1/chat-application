"""Pages that are pictures: not read, but counted so that the user is told."""

import pytest

from backend.rag import blocks, document_text, documents, passages, store
from backend.rag.blocks import Picture, Text
from tests.rag.pdfs import make_pdf, make_pictures

WORDS = "The tenant pays the rent on the first day of every month, in full."


def _pictures(data: bytes) -> list[int]:
    return [number for number, found in document_text.extract("a.pdf", data)[2]
            if any(isinstance(block, Picture) for block in found)]


def test_pages_that_are_pictures_are_found():
    data = make_pictures((WORDS, 0), ("", 1), ("Page 3", 0.9), (WORDS, 1), ("", 0), ("", 0.1))
    # Not: one with its text (a scan that was read), a blank one, a small logo.
    assert _pictures(data) == [2, 3]


def test_a_picture_in_a_form_counts():
    from io import BytesIO

    import pypdf
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, RectangleObject

    writer = pypdf.PdfWriter()
    form = DecodedStreamObject()
    form.set_data(b"q 300 0 0 400 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 /F /AHx ID 80> EI Q")
    form.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Form"),
                 NameObject("/BBox"): RectangleObject((0, 0, 300, 400))})
    page = writer.add_blank_page(300, 400)
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/XObject"): DictionaryObject(
        {NameObject("/Fm0"): writer._add_object(form)})})
    drawn = DecodedStreamObject()
    drawn.set_data(b"/Fm0 Do")
    page[NameObject("/Contents")] = writer._add_object(drawn)
    out = BytesIO()
    writer.write(out)
    assert _pictures(out.getvalue()) == [1]


def test_a_picture_in_strips_counts_as_one():
    from tests.rag.pdfs import make_page

    strip = "q 300 0 0 100 0 {} cm BI /W 1 /H 1 /CS /G /BPC 8 /F /AHx ID 80> EI Q"
    assert _pictures(make_page([], more="\n".join(strip.format(y) for y in (0, 100, 200, 300)))) == [1]


def test_plain_reading_does_not_look_for_pictures(monkeypatch):
    monkeypatch.setenv("DOCUMENT_LAYOUT", "0")
    assert _pictures(make_pictures((WORDS, 0), ("", 1))) == []


def test_a_picture_is_no_passage_and_goes_through_json():
    pages = [(1, [Text("Words"), Picture()]), (2, [Picture()])]
    assert passages.split(pages) == [(1, "Words")]
    assert blocks.from_json(blocks.to_json(pages)) == pages
    assert blocks.flat(pages[0][1]) == pages[0][1]


def test_a_document_says_how_many_pages_were_not_read(rag_db):
    doc = documents.add(1, "a.pdf", make_pictures((WORDS, 0), ("", 1), ("", 1)))
    assert (doc["pages"], doc["picture_pages"], doc["chunks"]) == (3, 2, 1)
    assert documents.list_documents(1)[0][0]["picture_pages"] == 2
    assert documents.add(1, "b.pdf", make_pdf("Only words"))["picture_pages"] == 0
    scan = documents.add(1, "c.pdf", make_pictures(("", 1)))
    assert (scan["status"], scan["picture_pages"]) == ("no_text", 1)


def test_a_new_version_brings_its_own_count(rag_db):
    doc = documents.add(1, "a.pdf", make_pictures((WORDS, 0), ("", 1)))
    shown, _, _ = documents.replace(1, doc["id"], "a.pdf", make_pictures((WORDS + " More.", 0)))
    assert shown["picture_pages"] == 0


def test_an_older_database_gains_the_count(rag_db):
    documents.add(1, "a.txt", b"hello")
    store.write(lambda conn: conn.execute("ALTER TABLE documents DROP COLUMN picture_pages"))
    store.init_db()
    assert documents.list_documents(1)[0][0]["picture_pages"] == 0
