"""PDFs are read by a process of their own: what it may do, and what the service
does when it fails or answers something else."""

import json
import logging
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import pytest

from backend.rag import blocks, document_text, limits, store
from backend.rag.blocks import Table, Text
from tests.rag.pdfs import make_bomb, make_pdf

UNREADABLE = "This PDF could not be read."


def _command(monkeypatch, code: str) -> None:
    monkeypatch.setattr(document_text, "READ_COMMAND", [sys.executable, "-c", code])


def _answers(monkeypatch, tmp_path, answer: str) -> None:
    (tmp_path / "answer").write_text(answer)
    _command(monkeypatch, "import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write("
                          f"open({str(tmp_path / 'answer')!r}, 'rb').read())")


@pytest.fixture
def children(monkeypatch):
    """The processes started; each must have ended and been collected."""
    started, popen = [], subprocess.Popen

    def start(*args, **kwargs):
        started.append(popen(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(document_text.subprocess, "Popen", start)
    return started


def _refused(data: bytes = b"%PDF-1.7") -> str:
    with pytest.raises(store.InvalidInput) as refused:
        document_text.extract("a.pdf", data)
    return str(refused.value)


@pytest.mark.parametrize("code", [
    "import time; time.sleep(60)",
    "import os, time; os.close(1); time.sleep(60)",
    "import sys, time; sys.stdout.write('{'); sys.stdout.flush(); time.sleep(60)"])
def test_a_reader_that_hangs_is_killed(monkeypatch, children, caplog, code):
    monkeypatch.setattr(document_text, "READ_SECONDS", 1)
    _command(monkeypatch, code)
    started = time.monotonic()
    # More than a pipe holds, so writing it must not wait for ever either.
    assert _refused(b"%PDF-1.7" + b"x" * 1_000_000) == UNREADABLE
    assert time.monotonic() - started < 20
    assert [child.returncode for child in children] == [-9]
    assert "reason=time" in caplog.text


@pytest.mark.parametrize("ending,refused", [("time.sleep(60)", True), ("print(answer)", False)])
def test_what_the_reader_started_ends_with_it(monkeypatch, tmp_path, ending, refused):
    # Two starts of Python must fit in it, on a busy computer too.
    monkeypatch.setattr(document_text, "READ_SECONDS", 5 if refused else 60)
    _command(monkeypatch, f"""
import subprocess, sys, time
answer = '{{"pages": [[1, []]], "plain": 1}}'
other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                         stdout=subprocess.DEVNULL)
open({str(tmp_path / 'pid')!r}, "w").write(str(other.pid))
{ending}""")
    if refused:
        assert _refused() == UNREADABLE
    else:
        assert document_text.extract("a.pdf", b"%PDF-1.7")[1] == 1
    status = Path("/proc", (tmp_path / "pid").read_text(), "stat")
    for _ in range(500):  # it is dying; "Z" is one nobody has collected yet
        try:
            if status.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return
        except (FileNotFoundError, ProcessLookupError):  # gone, perhaps while we read
            return
        time.sleep(0.02)
    pytest.fail("a process the reader started is still running")


def test_a_reader_left_alone_ends_by_itself(monkeypatch, caplog):
    _command(monkeypatch, """
from backend.rag import limits, read_pdf
limits.READ_SECONDS = 1
read_pdf._limit_process()
while True: pass""")
    started = time.monotonic()
    assert _refused() == UNREADABLE and "reason=exit exit=-9" in caplog.text
    assert time.monotonic() - started < 10


def test_a_reader_that_crashes_is_a_refusal(monkeypatch, children, caplog):
    _command(monkeypatch, "import os; os.abort()")
    assert _refused() == UNREADABLE
    records = [r for r in caplog.records if r.name == document_text.__name__]
    assert [r.levelno for r in records] == [logging.WARNING] * 2
    assert all("exit=-6" in r.getMessage() for r in records)
    assert [child.returncode for child in children] == [-6, -6]


def test_a_file_that_crashes_the_layout_reader_is_read_without_it(monkeypatch, children, caplog):
    _command(monkeypatch, """
import os, sys
from backend.rag import read_pdf
if sys.argv[-1] == "1": os.abort()
read_pdf.main()""")
    with caplog.at_level(logging.INFO):
        assert document_text.extract("a.pdf", make_pdf("Words"))[2] == [(1, [Text("Words")])]
    assert [child.returncode for child in children] == [-6, 0]
    assert "layout of a PDF crashed exit=-6" in caplog.text and "plain=1" in caplog.text


def test_a_crash_leaves_the_second_reader_only_the_time_that_is_left(monkeypatch, children):
    deadlines, run = [], document_text._run_reader

    def reader(command, data, most, deadline):
        deadlines.append(deadline)
        return run(command, data, most, deadline)

    monkeypatch.setattr(document_text, "_run_reader", reader)
    _command(monkeypatch, "import os, time; time.sleep(0.2); os.abort()")
    started = time.monotonic()
    assert _refused() == UNREADABLE
    assert len(children) == 2 and deadlines[0] == deadlines[1]
    assert deadlines[0] - started < document_text.READ_SECONDS + 0.1


def test_a_reader_that_cannot_start_is_a_refusal(monkeypatch):
    monkeypatch.setattr(document_text, "READ_COMMAND", ["/nonexistent"])
    assert _refused() == UNREADABLE


def test_a_reader_that_writes_without_end_is_killed(monkeypatch, children, caplog):
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS", "1")
    _command(monkeypatch, "import sys\nwhile True: sys.stdout.write('x' * 65536)")
    assert _refused() == UNREADABLE
    assert children[0].returncode is not None and "reason=size" in caplog.text


@pytest.mark.parametrize("answer", [
    "not json", "", "[]", "{}", "[" * 100_000, '{"refused": "MARKER-7Q"}',
    '{"refused": "unreadable", "cause": "MARKER-7Q"}', '{"refused": "unreadable", "cause": []}',
    '{"refused": "unreadable"}', '{"refused": []}',
    '{"pages": [], "plain": 0}', '{"pages": [[1, ["a"]]]}', '{"pages": [[2, ["a"]]], "plain": 1}',
    '{"pages": [[true, ["a"]]], "plain": 1}', '{"pages": [[1, [7]]], "plain": 1}',
    '{"pages": [[1, [{"header": [], "rows": [[1]], "caption": ""}]]], "plain": 1}',
    '{"pages": [[1, [{"header": [], "rows": []}]]], "plain": 1}',
    '{"pages": [[1, []], [2, []], [3, []]], "plain": 3}',
    '{"pages": [[1, ["a"]]], "plain": 1, "cause": "MARKER-7Q"}',
    '{"pages": [[1, ["a"]]], "plain": 1, "cause": []}'])
def test_output_that_is_not_ours_is_a_refusal(monkeypatch, tmp_path, caplog, answer):
    monkeypatch.setenv("DOCUMENT_MAX_PAGES", "2")
    _answers(monkeypatch, tmp_path, answer)
    assert _refused() == UNREADABLE
    assert "MARKER" not in caplog.text


def test_the_reader_gets_no_secrets(monkeypatch):
    for name in ("DATABASE_KEY", "GEMINI_API_KEY", "INTERNAL_SERVICE_TOKEN"):
        monkeypatch.setenv(name, "secret")
    _command(monkeypatch, "import json, os; print(json.dumps("
                          "{'pages': [[1, [' '.join(os.environ)]]], 'plain': 1}))")
    _, _, [(_, [names])] = document_text.extract("a.pdf", b"%PDF-1.7")
    # Python itself may add LC_CTYPE.
    assert set(names.text.split()) <= {"PATH", "LANG", "LD_LIBRARY_PATH", "LC_CTYPE"}


def test_the_reader_is_limited(monkeypatch):
    _command(monkeypatch, """
import json, resource
from backend.rag import read_pdf
read_pdf._limit_process()
found = [resource.getrlimit(resource.RLIMIT_AS)[1], resource.getrlimit(resource.RLIMIT_CORE)[1],
         resource.getrlimit(resource.RLIMIT_CPU)[1],
         int(open("/proc/self/oom_score_adj").read())]
print(json.dumps({"pages": [[1, [str(found)]]], "plain": 1}))""")
    _, _, [(_, [found])] = document_text.extract("a.pdf", b"%PDF-1.7")
    assert found.text == str([256 * 1024 ** 2, 0, 100, 1000])


def test_a_system_without_the_kill_order_still_reads(monkeypatch):
    _command(monkeypatch, """
from backend.rag import read_pdf
read_pdf.KILL_ORDER = "/nonexistent/file"
read_pdf.main()""")
    assert document_text.extract("a.pdf", make_pdf("Words"))[2] == [(1, [Text("Words")])]


def test_a_hostile_pdf_stays_under_the_memory_limit(monkeypatch, tmp_path):
    peak = tmp_path / "peak"
    _command(monkeypatch, f"""
from backend.rag import read_pdf
read_pdf.main()
status = open("/proc/self/status").read()
open({str(peak)!r}, "w").write(status.split("VmHWM:")[1].split()[0])""")
    assert _refused(make_bomb()) == UNREADABLE
    assert int(peak.read_text()) < 256 * 1024  # kB
    assert document_text.extract("a.pdf", make_pdf("Words"))[2] == [(1, [Text("Words")])]


@pytest.mark.parametrize("module,without", [
    ("backend.rag.server", ("pypdf", "pypdfium2")),
    ("backend.rag.read_pdf", ("sqlcipher3", "google", "grpc", "dotenv", "pypdf", "pypdfium2"))])
def test_the_service_loads_no_pdf_parser(module, without):
    code = f"import sys, {module}; print(*(name for name in {without!r} if name in sys.modules))"
    done = subprocess.run([sys.executable, "-c", code], cwd=document_text._ROOT,
                          capture_output=True, text=True, check=True)
    assert done.stdout.split() == []


def test_no_document_text_in_the_log(caplog):
    with caplog.at_level(logging.DEBUG):
        document_text.extract("a.pdf", make_pdf("MARKER-7Q", "", "MARKER-7Q again"))
    [record] = [r for r in caplog.records if r.name == document_text.__name__]
    assert record.levelno == logging.INFO
    assert record.getMessage().startswith("Read a PDF pages=3 tables=0 pictures=0 plain=0 ms=")
    assert "MARKER" not in caplog.text


@pytest.mark.parametrize("data,message", [
    (make_pdf("hidden", password="pw"), "This PDF is password protected."),
    (make_pdf("opens at once", password=""), "This PDF is password protected."),
    (make_pdf("a", "b", "c"), "This PDF has more than 2 pages."),
    (make_pdf("word " * 400), "This document is too long."),
    (make_pdf(), UNREADABLE), (b"%PDF-broken", UNREADABLE)])
def test_what_the_reader_refuses(monkeypatch, data, message):
    monkeypatch.setenv("DOCUMENT_MAX_PAGES", "2")
    monkeypatch.setenv("DOCUMENT_MAX_CHUNKS", "1")
    assert _refused(data) == message


@pytest.mark.parametrize("cause,setup", [
    ("import", "import sys; sys.modules['pypdfium2'] = None"),
    ("parser", "import pypdfium2; pypdfium2.PdfDocument = None"),
    ("memory", "def fail(data): raise MemoryError\nread_pdf._Layout = fail"), ("", "")])
def test_the_log_says_why_the_layout_was_not_read(monkeypatch, caplog, cause, setup):
    """Else a broken pypdfium2 would only show as files without tables."""
    _command(monkeypatch, f"from backend.rag import read_pdf\n{setup}\nread_pdf.main()")
    with caplog.at_level(logging.DEBUG):
        assert document_text.extract("a.pdf", make_pdf("MARKER-7Q"))[1] == 1
    warnings = [r.getMessage() for r in caplog.records
                if r.name == document_text.__name__ and r.levelno == logging.WARNING]
    assert warnings == ([f"The layout of a PDF was not read cause={cause}"] if cause else [])
    assert "MARKER" not in caplog.text


@pytest.mark.parametrize("cause,setup,data", [
    ("import", "import sys; sys.modules['pypdf'] = sys.modules['pypdfium2'] = None", make_pdf("MARKER-7Q")),
    ("memory", "", make_bomb()),
    ("time", "read_pdf.MAX_READ_SECONDS = -1", make_pdf("MARKER-7Q")),
    ("parser", "", b"%PDF-broken MARKER-7Q"), ("parser", "", make_pdf())])
def test_the_log_says_why_a_pdf_was_unreadable(monkeypatch, caplog, cause, setup, data):
    _command(monkeypatch, f"from backend.rag import read_pdf\n{setup}\nread_pdf.main()")
    with caplog.at_level(logging.DEBUG):
        assert _refused(data) == UNREADABLE
    # The first may say that pdfium crashed: it does when memory runs out.
    record = [r for r in caplog.records if r.name == document_text.__name__][-1]
    assert record.levelno == logging.WARNING
    assert record.getMessage().startswith(f"A PDF was unreadable cause={cause} ms=")
    assert "MARKER" not in caplog.text


ROWS = '{"header":[],"caption":"","rows":[%s]}'


@pytest.mark.parametrize("block", [
    ROWS % ",".join(["[]"] * 900_000), ROWS % ",".join(["[]"] * 160_000),
    ROWS % ",".join(['["ab"]'] * 160_000), ROWS % ",".join(["{}"] * 900_000),
    ROWS % f'[{",".join([chr(34) + "ab" + chr(34)] * 500_000)}]',
    ROWS % f'[{",".join([chr(34) * 2] * 1000)}],{",".join(["[]"] * 1000)}',  # each row is padded
    ",".join(['""'] * 11_000), "[" * 2_000_000])
def test_an_answer_of_many_small_parts_is_refused_cheaply(monkeypatch, tmp_path, block):
    _answers(monkeypatch, tmp_path, f'{{"pages":[[1,[{block}]]],"plain":1}}')
    tracemalloc.start()
    try:
        assert _refused() == UNREADABLE
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 60_000_000


@pytest.mark.parametrize("pages", [
    # 450,000 characters, three bytes each, then as much punctuation as can be.
    [(n, [Text("\u0915" * 9000)]) for n in range(1, 51)],
    [(n, [Text(',[{"\n\\' * 1500)]) for n in range(1, 51)],
    # 50 pages of 100 rows and 30 columns, half of it empty, captions and text between.
    [(n, [Text("Prices"), Table(["name"] * 30, [["123", ""] * 15] * 99, "Prices"), Text("End")])
     for n in range(1, 51)],
    [(n, [Text("Prices"), Table(["a", "b"], [["1", "2"]] * 2)] * 100) for n in range(1, 51)],
])
def test_the_largest_honest_documents_are_let_through(monkeypatch, tmp_path, pages):
    _answers(monkeypatch, tmp_path, f'{{"pages": {blocks.to_json(pages)}, "plain": 0}}')
    assert document_text._pdf_pages(b"%PDF-1.7") == pages


def test_pages_survive_their_json_form():
    pages = [(1, [Text('a "quoted" é \ud800\n\x00'), Table(["n"], [["1"], [""]], "cap")]), (2, []),
             (3, [Table([], [])])]
    assert blocks.from_json(blocks.to_json(pages)) == pages


@pytest.mark.parametrize("value,on", [(None, True), ("", True), ("1", True), ("0", False)])
def test_layout_can_be_switched_off(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv("DOCUMENT_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("DOCUMENT_LAYOUT", value)
    assert limits.layout_enabled() is on
    _command(monkeypatch, "import json, sys; print(json.dumps("
                          "{'pages': [[1, [sys.argv[-1]]]], 'plain': 1}))")
    assert document_text.extract("a.pdf", b"%PDF-1.7")[2] == [(1, [Text(str(int(on)))])]
