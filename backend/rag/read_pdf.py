"""Reads one PDF in a process of its own: a hostile file can crash or stall only
this. It loads no database, network or settings code.

python -m backend.rag.read_pdf <max_pages> <max_chars> <layout 0|1> takes the PDF
on stdin and writes {"pages": <blocks.to_json>, "plain": <pages read as plain
text>, "cause": <one of CAUSES: why the layout of the whole file was not read, else
"">}, {"refused": "encrypted"|"pages"|"long"} or {"refused": "unreadable", "cause":
<one of CAUSES>}.

With layout on, pypdfium2 gives the characters and drawn lines of a page and
layout.py makes blocks of them. A page where that fails, or gives other
characters than the page has, is read by pypdf as plain text."""

from __future__ import annotations

import ctypes
import io
import json
import math
import resource
import sys
import time
from collections import Counter

from backend.rag import blocks, layout, limits

# Address space. The host has 512 MB for every service. Ordinary PDFs, and 50
# dense pages of nearly 4 MB, need up to 83 MB.
MEMORY_BYTES = 256 * 1024 ** 2
KILL_ORDER = "/proc/self/oom_score_adj"  # 1000: the first to go when memory runs out
# A hostile PDF may take very long to read; both are checked between pages, the
# first also between characters. The service waits limits.READ_SECONDS.
LAYOUT_SECONDS = 50  # after this the remaining pages are read as plain text
MAX_READ_SECONDS = 90
# A page with less text than this that a picture covers this much of was not read: a
# scan or a photo, perhaps with a page number or a stamp.
PICTURE_TEXT = 50  # characters, spaces left out
PICTURE_PART = 0.5
_MAX_OBJECTS = 5_000  # looked at on such a page
_HYPHENS = (0xFFFE, 2)  # what pdfium gives for one that ends a line


CAUSES = ("import", "memory", "time", "parser")  # why reading failed; logged


class Refused(Exception):
    """The file cannot be used; the message is the reason's name."""


class Unreadable(Exception):
    """The message is one of CAUSES."""


def _limit_process() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    # The service stops a slow reader itself; this is for one whose service has died.
    resource.setrlimit(resource.RLIMIT_CPU, (limits.READ_SECONDS, limits.READ_SECONDS))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # a crash writes no copy of the file
    try:
        with open(KILL_ORDER, "w") as order:
            order.write("1000")
    except OSError:
        pass  # not Linux, or not allowed: the memory limit still holds


class _Plain:
    """The pages as pypdf reads them."""

    def __init__(self, data: bytes):
        import pypdf

        self._reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
        if self._reader.is_encrypted:
            raise Refused("encrypted")

    def __len__(self) -> int:
        return len(self._reader.pages)

    def blocks(self, index: int) -> list[blocks.Block]:
        return [blocks.Text(self._reader.pages[index].extract_text() or "")]


class _Layout:
    """The pages as pdfium reads them. Close it after its pages."""

    def __init__(self, data: bytes):
        import pypdfium2
        import pypdfium2.raw

        self._raw = pypdfium2.raw
        try:
            self._pdf = pypdfium2.PdfDocument(data)
        except pypdfium2.PdfiumError as exc:
            if getattr(exc, "err_code", None) == self._raw.FPDF_ERR_PASSWORD:
                raise Refused("encrypted") from None
            raise
        # It opens at once when the password is empty.
        if self._raw.FPDF_GetSecurityHandlerRevision(self._pdf) != -1:
            self.close()
            raise Refused("encrypted")

    def __len__(self) -> int:
        return len(self._pdf)

    def close(self) -> None:
        self._pdf.close()

    def blocks(self, index: int, most: int, deadline: float) -> list[blocks.Block]:
        """The blocks of a page of at most `most` characters."""
        page = self._pdf[index]
        try:
            if not self._raw.FPDFPage_CountObjects(page):
                return []
            text = page.get_textpage()
            try:
                found = self._words(text, most, deadline)
            finally:
                text.close()
            if not found:  # pypdf may see some
                raise Unreadable("parser")
            turns = Counter()
            for word, turn in found:
                turns[turn] += len(word.text)
            # The way most of the text runs is upright, whatever /Rotate says.
            upright = max((turn for turn in turns if turn is not None),
                          key=turns.__getitem__, default=0)
            box = page.get_bbox()
            words = [layout.Word(word.text, *_turned(word[1:], box, upright))
                     for word, turn in found if turn == upright]
            aside = [word.text for word, turn in found if turn != upright]
            left, top, right, bottom = _turned(box, box, upright)
            result = layout.page_blocks(words, self._rules(page, box, upright), right - left)
        finally:
            page.close()
        if aside:  # a watermark, or a name written up the side
            result.append(blocks.Text(" ".join(aside)))
        if _characters(word.text for word, _ in found) != _characters(_texts(result)):
            raise Unreadable("parser")
        return result

    def is_picture(self, index: int) -> bool:
        """Whether pictures cover most of the page. Scans often come in strips, or in
        a form, which then counts as a whole."""
        raw = self._raw
        page = self._pdf[index]
        try:
            left, bottom, right, top = page.get_bbox()
            box = [ctypes.c_float() for _ in range(4)]
            covered = 0.0
            for at in range(min(raw.FPDFPage_CountObjects(page), _MAX_OBJECTS)):
                found = raw.FPDFPage_GetObject(page, at)
                if self._shows_picture(found) and raw.FPDFPageObj_GetBounds(
                        found, *map(ctypes.byref, box)):
                    x0, y0, x1, y1 = (side.value for side in box)
                    covered += (max(0, min(x1, right) - max(x0, left))
                                * max(0, min(y1, top) - max(y0, bottom)))
            return covered >= PICTURE_PART * (right - left) * (top - bottom) > 0
        finally:
            page.close()

    def _shows_picture(self, found, depth: int = 3) -> bool:
        raw = self._raw
        kind = raw.FPDFPageObj_GetType(found)
        if kind != raw.FPDF_PAGEOBJ_FORM:
            return kind == raw.FPDF_PAGEOBJ_IMAGE
        return depth > 0 and any(
            self._shows_picture(raw.FPDFFormObj_GetObject(found, at), depth - 1)
            for at in range(min(raw.FPDFFormObj_CountObjects(found), 100)))

    def _words(self, text, most: int, deadline: float) -> list[tuple[layout.Word, int | None]]:
        """[(word in page coordinates, its quarter turns or None if askew)]"""
        raw = self._raw
        found = []
        letters: list[str] = []
        box = raw.FS_RECTF()
        box_at = ctypes.byref(box)
        get_code, get_box = raw.FPDFText_GetUnicode, raw.FPDFText_GetLooseCharBox
        left = bottom = right = top = 0.0
        turn = 0
        broken = False  # pdfium began a new line here; it does so after x² too

        def add_word():
            if letters:
                word = "".join(letters)
                if not word.isascii():  # it gives halves of the characters past U+FFFF
                    word = word.encode("utf-16", "surrogatepass").decode("utf-16", "surrogatepass")
                found.append((layout.Word(word, left, bottom, right, top), turn))
                letters.clear()

        for at in range(raw.FPDFText_CountChars(text)):
            if not at % 1024 and time.monotonic() > deadline:
                raise Unreadable("time")
            code = get_code(text, at)
            letter = chr(code)
            if code <= 32 or letter.isspace():
                if raw.FPDFText_IsGenerated(text, at) != 1:
                    if code < 32 and raw.FPDFText_HasUnicodeMapError(text, at) == 1:
                        raise Unreadable("parser")  # a sign it cannot name; pypdf may
                    if code in (9, 10, 13) or code >= 32:
                        add_word()
                        continue
                elif code in (10, 13):
                    broken = True
                    continue
                else:
                    add_word()
                    continue
            most -= 1
            if most < 0:
                raise Refused("long")
            get_box(text, at, box_at)
            x0, y0, x1, y1 = box.left, box.bottom, box.right, box.top
            # pdfium does not mark every gap between cells either.
            if letters and (broken or not (turn == 0 and -1 < x0 - right < 0.5)) and not _goes_on(
                    (left, bottom, right, top), (x0, y0, x1, y1), turn, broken):
                add_word()
            broken = False
            if letters:
                if x0 < left:
                    left = x0
                if x1 > right:
                    right = x1
                if y0 < bottom:
                    bottom = y0
                if y1 > top:
                    top = y1
            else:
                left, bottom, right, top = x0, y0, x1, y1
                turns = raw.FPDFText_GetCharAngle(text, at) / (math.pi / 2)
                turn = round(turns) % 4 if abs(turns - round(turns)) < 0.05 else None
            if code in _HYPHENS and raw.FPDFText_IsHyphen(text, at) == 1:
                letters.append("-")
                add_word()
            else:
                letters.append(letter)
        add_word()
        return found

    def _rules(self, page, box, upright: int) -> list[layout.Rule]:
        """The upright and level lines and boxes drawn on the page itself; none if
        there are too many to be tables."""
        raw = self._raw
        rules: list[layout.Rule] = []
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        matrix, x, y = raw.FS_MATRIX(), ctypes.c_float(), ctypes.c_float()
        points = 0
        for at in range(raw.FPDFPage_CountObjects(page)):
            path = raw.FPDFPage_GetObject(page, at)
            if raw.FPDFPageObj_GetType(path) != raw.FPDF_PAGEOBJ_PATH:
                continue
            raw.FPDFPath_GetDrawMode(path, ctypes.byref(fill), ctypes.byref(stroke))
            if not fill.value and not stroke.value:
                continue
            raw.FPDFPageObj_GetMatrix(path, ctypes.byref(matrix))
            a, b, c, d, e, f = (getattr(matrix, name) for name in "abcdef")
            count = raw.FPDFPath_CountSegments(path)
            points += count
            if points > 5 * layout.MAX_RULES:
                return []
            line: list[tuple[float, float]] = []
            for number in range(count):
                segment = raw.FPDFPath_GetPathSegment(path, number)
                raw.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y))
                point = (a * x.value + c * y.value + e, b * x.value + d * y.value + f)
                kind = raw.FPDFPathSegment_GetType(segment)
                if kind != raw.FPDF_SEGMENT_LINETO:  # a move, or a curve: no line to here
                    rules += _sides(line)
                    line = []
                line.append(point)
                if raw.FPDFPathSegment_GetClose(segment) and line[-1] != line[0]:
                    line.append(line[0])
            rules += _sides(line)
            if len(rules) > layout.MAX_RULES:
                return []
        return [layout.Rule(*_turned(rule, box, upright)) for rule in rules]


def _turned(box, page, turns: int) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) in page coordinates as (x0, top, x1, bottom) from
    the top left of the page once turned so that its text is upright."""
    left, bottom, right, top = box
    page_left, page_bottom, page_right, page_top = page
    if turns == 0:
        return left - page_left, page_top - top, right - page_left, page_top - bottom
    if turns == 1:  # the text runs down
        return page_top - top, page_right - right, page_top - bottom, page_right - left
    if turns == 2:
        return page_right - right, bottom - page_bottom, page_right - left, top - page_bottom
    return bottom - page_bottom, left - page_left, top - page_bottom, right - page_left


def _goes_on(word, letter, turn: int | None, broken: bool) -> bool:
    """Whether the letter is part of the word: no space between them and, where
    pdfium began a new line, on the same one."""
    if turn is None:
        return not broken
    along, over = (0, 1) if turn % 2 == 0 else (1, 0)
    size = min(word[over + 2] - word[over], letter[over + 2] - letter[over])
    apart = max(letter[along] - word[along + 2], word[along] - letter[along + 2])
    if apart > 0.2 * size:
        return False
    shared = min(word[over + 2], letter[over + 2]) - max(word[over], letter[over])
    return not broken or (shared > size / 2 and apart > -size / 2)


def _sides(line: list[tuple[float, float]]) -> list[tuple[float, float, float, float]]:
    """The level and upright parts of a line through these points, as boxes; a
    rectangle is one box."""
    if len(line) < 2:
        return []
    xs, ys = [x for x, _ in line], [y for _, y in line]
    parts = [(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
             for (x0, y0), (x1, y1) in zip(line, line[1:])
             if abs(x0 - x1) < 0.5 or abs(y0 - y1) < 0.5]
    if len(line) == 5 and len(parts) == 4 and line[0] == line[4]:
        return [(min(xs), min(ys), max(xs), max(ys))]
    return parts


def _texts(page: list[blocks.Block]):
    """Every text on the page once: a caption is also in the text above its table."""
    for block in page:
        if isinstance(block, blocks.Text):
            yield block.text
        else:
            yield from block.header
            for row in block.rows:
                yield from row


def _characters(texts) -> Counter:
    return Counter("".join("".join(texts).split()))


def read(data: bytes, max_pages: int, max_chars: int,
         tables: bool) -> tuple[blocks.Pages, int, str]:
    """(pages, how many of them pypdf read as plain text, why it had to read them all
    or "")"""
    started = time.monotonic()
    found, cause = None, ""
    if tables:
        try:
            found = _Layout(data)
        except Refused:
            raise
        except Exception as exc:  # pypdf reads some that pdfium does not
            cause = _cause(exc)
    if not found:
        return *_read(None, data, max_pages, max_chars, started), cause
    try:
        if not len(found):
            return *_read(None, data, max_pages, max_chars, started), "parser"
        pages, plain = _read(found, data, max_pages, max_chars, started)
        return layout.join_pages(pages), plain, ""
    finally:
        found.close()


def _read(found: _Layout | None, data: bytes, max_pages: int, max_chars: int,
          started: float) -> tuple[blocks.Pages, int]:
    plain = None if found else _Plain(data)
    count = len(found or plain)
    if count < 1:
        raise Unreadable("parser")
    if count > max_pages:
        raise Refused("pages")
    pages: blocks.Pages = []
    plain_pages = 0
    for index in range(count):
        spent = time.monotonic() - started
        if spent > MAX_READ_SECONDS:
            raise Unreadable("time")
        page = None
        if found and spent < LAYOUT_SECONDS:
            try:
                page = found.blocks(index, max_chars, started + LAYOUT_SECONDS)
            except Refused:
                raise
            except Exception:  # this page alone is read by pypdf
                pass
        if page is None:
            plain = plain or _Plain(data)
            page = plain.blocks(index)
            plain_pages += 1
        text = [block.text for block in blocks.flat(page)]
        max_chars -= sum(map(len, text))
        if max_chars < 0:
            raise Refused("long")
        if found and len("".join("".join(text).split())) < PICTURE_TEXT:
            try:
                if found.is_picture(index):
                    page = [*page, blocks.Picture()]
            except Exception:  # only a hint: the text is what matters
                pass
        pages.append((index + 1, page))
    return pages, plain_pages


def _within_limits(pages: blocks.Pages, max_pages: int, max_chars: int) -> blocks.Pages:
    """The pages, tables as plain lines from where the service would refuse them:
    it bounds the cells, the blocks and the length of the whole answer."""
    cells, spare = max_chars // limits.CELL_CHARS, limits.SPARE_BYTES
    parts = limits.BLOCKS_PER_PAGE * max_pages
    found: blocks.Pages = []
    for at, (number, page) in enumerate(pages):
        tables = [block for block in page if isinstance(block, blocks.Table)]
        if tables:
            page_cells = sum(map(blocks.size, tables))
            flat = blocks.flat(page)
            text = sum(len(block.text) for block in flat if isinstance(block, blocks.Text))
            # Beyond four bytes for each character of the page, which it always has.
            extra = max(0, len(blocks.to_json([(number, page)]).encode("utf-8", "surrogatepass"))
                        - 4 * text)
            waiting = len(pages) - at - 1  # each may be one block
            if page_cells > cells or extra > spare or len(page) + waiting > parts:
                page = [blocks.Text("\n\n".join(block.text for block in flat
                                                if isinstance(block, blocks.Text))),
                        *(block for block in flat if isinstance(block, blocks.Picture))]
            else:
                cells -= page_cells
                spare -= extra
        parts -= len(page)
        found.append((number, page))
    return found


def _cause(exc: Exception) -> str:
    if isinstance(exc, Unreadable):
        return str(exc)
    if isinstance(exc, ImportError):
        return "import"
    return "memory" if isinstance(exc, MemoryError) else "parser"


def main() -> None:
    _limit_process()
    max_pages, max_chars, tables = map(int, sys.argv[1:])
    cause = ""
    try:
        pages, plain, why = read(sys.stdin.buffer.read(), max_pages, max_chars, bool(tables))
        pages = _within_limits(pages, max_pages, max_chars)
        answer = f'{{"pages": {blocks.to_json(pages)}, "plain": {plain}, "cause": "{why}"}}'
    except Refused as exc:
        answer = json.dumps({"refused": str(exc)})
    except Exception as exc:  # whatever the parser fails with
        cause = _cause(exc)
    if cause:  # out here, where all that the reading held is free again
        answer = json.dumps({"refused": "unreadable", "cause": cause})
    # A PDF may hold halves of characters, which plain UTF-8 cannot.
    sys.stdout.buffer.write(answer.encode("utf-8", "surrogatepass"))


if __name__ == "__main__":
    main()
