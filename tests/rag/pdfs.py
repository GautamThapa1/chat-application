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


# Where a page of 300 x 400 as it is read puts a point (x to the right, y down from
# the top left) when it is stored turned: the matrix that turns the text with it.
_TURNS = {0: (1, 0, 0, 1, 0, 0), 90: (0, 1, -1, 0, 400, 0),
          180: (-1, 0, 0, -1, 300, 400), 270: (0, -1, 1, 0, 0, 300)}


def make_page(cells, rules=(), rotate: int = 0, more: str = "") -> bytes:
    """One page that reads 300 x 400 upright: (x, y, text) with y from the top to the
    foot of the text, and rules (x0, y0, x1, y1), drawn as lines; `more` is drawn as
    it is. With `rotate` it is stored turned, and /Rotate turns it back."""
    writer = pypdf.PdfWriter()
    size = (300, 400) if rotate % 180 == 0 else (400, 300)
    page = writer.add_blank_page(*size)
    drawn = ["q {} {} {} {} {} {} cm".format(*_TURNS[rotate])]
    drawn += [f"{x0} {400 - y0} m {x1} {400 - y1} l S" for x0, y0, x1, y1 in rules]
    drawn += [f"BT /F1 10 Tf {x} {400 - y} Td ({text}) Tj ET" for x, y, text in cells]
    stream = DecodedStreamObject()
    stream.set_data("\n".join([*drawn, more, "Q"]).encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    page[NameObject("/Resources")] = _resources(writer)
    if rotate:
        page.rotate(rotate)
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


def make_pictures(*pages: tuple[str, float]) -> bytes:
    """A page of 300 x 400 for each (text, the part of its height a picture covers)."""
    writer = pypdf.PdfWriter()
    for text, part in pages:
        picture = (f"q 300 0 0 {400 * part} 0 0 cm "
                   "BI /W 1 /H 1 /CS /G /BPC 8 /F /AHx ID 80> EI Q") if part else ""
        writer.append(io.BytesIO(make_page([(20, 30, text)] if text else [], more=picture)))
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()
