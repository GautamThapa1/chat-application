"""Small PDFs made in memory, one page per text ("" is a page with none)."""

import io
import zlib

import pypdf
from pypdf.generic import (
    DecodedStreamObject, DictionaryObject, EncodedStreamObject, NameObject)


def _resources(writer: pypdf.PdfWriter) -> DictionaryObject:
    font = writer._add_object(DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica")}))
    return DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})


def make_pdf(*pages: str, password: str | None = None) -> bytes:
    writer = pypdf.PdfWriter()
    resources = _resources(writer)
    for text in pages:
        page = writer.add_blank_page(width=300, height=300)
        if not text:
            continue
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = resources
    if password is not None:
        writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make_bomb() -> bytes:
    """A small file whose one page is three million text commands: reading it
    whole takes about 400 MB."""
    writer = pypdf.PdfWriter()
    stream = EncodedStreamObject()
    stream._data = zlib.compress(b"BT /F1 12 Tf (a) Tj ET\n" * 3_000_000)
    stream[NameObject("/Filter")] = NameObject("/FlateDecode")
    page = writer.add_blank_page(width=300, height=300)
    page[NameObject("/Contents")] = writer._add_object(stream)
    page[NameObject("/Resources")] = _resources(writer)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()
