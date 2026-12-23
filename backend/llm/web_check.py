"""Checking a written web answer against its pages, and showing it.

`problems` compares the facts code can see: every number (and month) must be in
a page the sentence cites, every name in some page read. It cannot see a
changed meaning, such as a dropped "not". `without` removes what failed, and
`render` turns `[n]` into the only links a reply can hold: the search's own.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlsplit

from backend.llm import web_search
from backend.llm.web_evidence import Source

_MONTHS = web_search.MONTHS
_MONTH_OF = {name[:length]: number for number, name in enumerate(_MONTHS, 1)
             for length in (3, 4, len(name))}
_NUMBER_WORDS = web_search.NUMBER_WORDS
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12, "mn": 1e6,
           "bn": 1e9, "tn": 1e12, "lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "crores": 1e7, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
_NUMBER = re.compile(
    r"\d[\d,]*(?:\.\d+)*(?:(?:[\s-]?(?:thousand|million|billion|trillion|mn|bn|tn|lakhs?|crores?)|[KMBT])\b)?|\d")
_ISO_DATE = re.compile(r"\b\d{4}-(\d\d)-\d\d")
_SLASH_DATE = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.]\d{2,4}\b")
_MONTH_NAMES = "|".join(sorted(_MONTH_OF, key=len, reverse=True))
_DATED_MONTH = re.compile(
    rf"(?i)\b({_MONTH_NAMES})\.?,?\s+\d|\d(?:st|nd|rd|th)?\s+({_MONTH_NAMES})\b")
_NAME = re.compile(r"[^\W\d_][\w'’]*(?:[.&][A-Za-z]\w*)*")
# Written with a capital without naming anything.
_ORDINARY = web_search.STARTERS | frozenset(_MONTH_OF) | frozenset("""
i i'm i've ok yes no not free paid note step steps option options version versions pros cons
about above almost approximately around below exactly nearly over roughly under up
monday tuesday wednesday thursday friday saturday sunday
""".split())
_LABEL_COLUMNS = ("", "feature", "aspect", "factor", "category", "criteria", "criterion", "detail",
                  "details", "attribute", "area", "topic", "question", "consideration", "spec")
_SAME = {"united states": ("u.s.", "us", "usa", "u.s"), "united kingdom": ("u.k.", "uk", "u.k"),
         "european union": ("eu",), "united nations": ("un",)}

_NO_COMMAND = "no page gives this command"

_MARK = re.compile(r"\[(\d{1,3})\]")
_MARK_LIST = re.compile(r"\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})+)\]")
_LEAD = re.compile(r"\s*(?:(?:[-*+]|\d{1,3}[.)])\s+|>\s*)*")
_HEADING = re.compile(r"\s*#{1,6}\s")
_FENCE = re.compile(r"\s*(?:```[^`]*$|~~~)")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_URL = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s'\"`|)>]+|\bwww\.\S+"
                  r"|(?<![\w/.-])[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}/[^\s'\"`|)>]*")
# The user's own thing in a command, which the page names otherwise.
_PLACEHOLDER = re.compile(r"(?i)<[\w -]+>|(?:my|your|example)[-_]?\w[\w.-]*|(?:my|your)")
# The end of a sentence, with the marks that follow it.
_END = re.compile(r"[.!?][\"'”’)*_]*(?:\s*\[\d{1,3}\])*(?=\s+[^\s\[]|\s*$)")
_ABBREVIATION = re.compile(
    r"(?:\b[A-Za-z]|\b(?:Dr|Mr|Mrs|Ms|St|vs|No|Inc|Ltd|Co|Corp|approx|Jr|Sr|etc))\.$")


@dataclass(frozen=True)
class Problem:
    sentence: str
    reason: str


@dataclass
class _Line:
    kind: str  # text, table, head (of a table), rule, heading, code, fence or blank
    lead: str  # the bullet or number before the first sentence
    parts: list[str]
    block: int  # lines next to each other share one

    def text(self) -> str:
        return self.lead + " ".join(self.parts)


def _sentences(text: str) -> list[str]:
    parts, start = [], 0
    for end in _END.finditer(text):
        if _ABBREVIATION.search(text[start:end.start() + 1]):
            continue
        parts.append(text[start:end.end()].strip())
        start = end.end()
    return [part for part in (*parts, text[start:].strip()) if part]


def _lines(answer: str) -> list[_Line]:
    answer = _MARK_LIST.sub(
        lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m[1])), answer)
    lines, block, code = [], 0, False
    for raw in answer.strip().splitlines():
        raw = raw.rstrip()
        if _FENCE.match(raw):
            code = not code
            lines.append(_Line("fence", raw, [], block))
        elif code:
            lines.append(_Line("code", "", [raw], block))
        elif not raw.strip():
            block += 1
            lines.append(_Line("blank", "", [], block))
        elif _HEADING.match(raw):
            lines.append(_Line("heading", raw, [], block))
        elif raw.lstrip().startswith("|"):
            if "-" in raw and not raw.strip(" \t:|-"):
                if lines and lines[-1].kind == "table":
                    lines[-1].kind = "head"
                lines.append(_Line("rule", raw, [], block))
            else:
                lines.append(_Line("table", "", [raw], block))
        else:
            lead = _LEAD.match(raw)[0]
            lines.append(_Line("text", lead, _sentences(raw[len(lead):]), block))
    if code:
        lines.append(_Line("fence", "```", [], block))
    return lines


# --- facts --------------------------------------------------------------------

def _number(token: str) -> tuple[str, float | None, bool]:
    """(the number as written, its value if it is one, whether it has a scale)."""
    digits = re.match(r"\d[\d,]*(?:\.\d+)*", token)[0]
    scale = _SCALES.get(token[len(digits):].strip(" -\u00a0"))
    plain = re.sub(r"\.00$", "", digits.replace(",", "").rstrip(","))
    plain = plain.lstrip("0") or "0" if "." not in plain else plain
    value = float(plain) if plain.count(".") <= 1 else None
    if scale and value is not None:
        return f"{value * scale:.0f}", value * scale, True
    return plain, value, False


class _Facts:
    """The numbers, months and words of some page text."""

    def __init__(self, text: str):
        found = [_number(token) for token in _NUMBER.findall(text)]
        self.numbers = {plain for plain, _, _ in found}
        self.values = [value for _, value, _ in found if value is not None]
        self.words = set(re.findall(r"[^\W_]+", _plain(text)))
        self.numbers |= {str(n) for word, n in _NUMBER_WORDS.items() if word in self.words}
        self.months = {_MONTH_OF[w] for w in self.words if w in _MONTH_OF}
        self.months |= {int(m) for m in _ISO_DATE.findall(text)}
        for pair in _SLASH_DATE.findall(text):
            self.months |= {int(n) for n in pair}

    def add_date(self, when: date | None) -> None:
        if when:
            self.numbers |= {str(when.day), str(when.year)}
            self.months.add(when.month)

    def has_number(self, token: str, percent: bool) -> bool:
        plain, value, scaled = _number(token)
        if plain in self.numbers:
            return True
        year = re.fullmatch(r"(?:19|20)\d\d", plain)
        if plain.count(".") == 1 and any(n.startswith(f"{plain}.") for n in self.numbers):
            return True  # version 3.14, from a page that says 3.14.2
        if not value or year or not (value >= 100 or scaled or percent):
            return False  # zero, a small number or a version must be written the same
        if scaled:
            return any(abs(v - value) <= value * 0.05 for v in self.values)
        if "." in plain:
            places = len(plain.split(".")[1])
        else:
            places = 0 if percent else -(len(plain) - len(plain.rstrip("0")))
        return any(round(v, places) == value and (percent or abs(v - value) <= value * 0.05)
                   for v in self.values)


def _plain(text: str) -> str:
    """For comparing words: lower case, no accents, no possessive."""
    text = unicodedata.normalize("NFD", web_search.normal(text)).replace("'s", " ")
    return "".join(c for c in text if not unicodedata.combining(c))


def _known_words(text: str) -> set[str]:
    words = set(re.findall(r"[^\W_]+", _plain(text)))
    low = f" {_plain(text)} "
    for name, short in _SAME.items():
        if any(re.search(rf"(?<!\w){re.escape(s)}(?!\w)", low) for s in short):
            words.update(name.split())
        if name in low:
            words.update(s for s in short)
    return words


def _spelled_out(claim: str, pages: str) -> set[str]:
    """Words of the claim that write out an abbreviation in the pages."""
    words, found = _NAME.findall(claim), set()
    for short in re.findall(r"\b[A-Z]{2,6}\b", pages):
        for start in range(len(words) - len(short) + 1):
            run = words[start:start + len(short)]
            if "".join(word[0] for word in run) == short:
                found.update(web_search.normal(word) for word in run)
    return found


def _is_short_for(name: str, pages: str) -> bool:
    """Whether the pages write out this abbreviation: NSA, National Security Agency."""
    return bool(re.fullmatch(r"[A-Z]{3,6}", name) and re.search(
        r"\b" + r"[\w'’-]*\s+(?:(?:of|for|and|the|on|in)\s+){0,2}".join(name) + r"\w", pages))


def _names(text: str) -> Iterable[str]:
    """Capitalised words that name something. A first word counts only before
    another capital or a number, since every first word has a capital."""
    text = re.sub(r"\*\*[^*\n]{1,60}:\*\*|\*\*[^*\n]{1,60}\*\*:", ". ", text)  # a label
    for piece in re.split(r"[.!?:;|]\s+|\|", _MARK.sub("", text)):
        words = list(_NAME.finditer(piece))
        for index, word in enumerate(words):
            if not word[0][0].isupper() or word[0].casefold() in _ORDINARY:
                continue
            opens = not re.search(r"\w", piece[:word.start()])
            after = piece[word.end():].lstrip()
            if opens and not re.match(r"[A-Z0-9]", after):
                continue
            yield word[0]


def _site(host: str) -> str:
    """example.com for docs.example.com; example.co.uk for www.example.co.uk."""
    labels = host.lower().rstrip(".").split(".")
    short = len(labels) > 2 and len(labels[-2]) <= 3 and len(labels[-1]) == 2
    return ".".join(labels[-3:] if short else labels[-2:])


def _squeezed(text: str) -> str:
    return " ".join(text.split())


def _code_allowed(line: str, sources: list[Source]) -> bool:
    """A command is shown only if a page gives all of it (the user's own names
    aside), and any address in it is on that page's own site or also given by a
    page of another site."""
    line = _squeezed(line)
    if not line or line.startswith("#") and not _URL.search(line):
        return True
    if not _URL.search(line.partition(" #")[2]):
        line = line.partition(" #")[0]  # a comment
    words = line.removeprefix("$ ").split()
    given = re.compile(r"(?<!\S)[`$(]*" + r"\s+".join(
        r"\S+" if _PLACEHOLDER.fullmatch(word) else re.escape(word) for word in words))
    holding = [s for s in sources if given.search(s.text)]
    for address in _URL.findall(line):
        host = urlsplit(address if "://" in address else f"//{address}").hostname or ""
        sites = {_site(urlsplit(s.url).hostname or "") for s in sources if address in s.text}
        if len(sites) < 2 and _site(host) not in sites:
            return False
        holding = [s for s in holding if address in s.text]
    return bool(holding)


def withheld(found: list[Problem], sources: list[Source]) -> bool:
    """Whether a command was removed only for its address: a page does give it."""
    return any(problem.reason == _NO_COMMAND and any(
        _squeezed(problem.sentence) in _squeezed(s.text) for s in sources) for problem in found)


def _span_allowed(code: str, sources: list[Source]) -> bool:
    """Inline code: one word is a name; more, or an address, is a command."""
    return not (_URL.search(code) or " " in code.strip()) or _code_allowed(code, sources)


def _heading_problem(line: _Line, facts: Iterable[_Facts], asked: _Facts) -> str:
    """Headings have no marks, so any page will do. Small counts ("Top 5") and
    numbering are the writer's own."""
    text = _MARK.sub("", _strip_code(re.sub(r"^\s*#+\s*(?:\d+[.)]\s)?", "", line.lead)))
    for match in _NUMBER.finditer(text):
        percent = text[match.end():].lstrip().startswith(("%", "percent"))
        small = re.fullmatch(r"\d|10", match[0]) and not percent and (
            text[:match.start()][-1:] not in ("$", "€", "£"))
        if not small and not any(p.has_number(match[0], percent) for p in (*facts, asked)):
            return f"{match[0].strip()} is in none of the pages"
    return ""


def _strip_code(text: str) -> str:
    return _CODE_SPAN.sub(" ", text)


def problems(answer: str, sources: list[Source], question: str, today: date) -> list[Problem]:
    """The sentences, table rows and code lines whose facts the pages lack."""
    known = {source.n: source for source in sources}
    asked = _Facts(question)
    asked.add_date(today)
    facts: dict[int, _Facts] = {}
    for source in sources:
        facts[source.n] = _Facts(f"{source.title}\n{source.text}")
        facts[source.n].add_date(web_search.published_on(source.published))
    everything = " ".join([question, *(
        f"{s.title} {s.text} {re.sub(r'[.-]', ' ', urlsplit(s.url).hostname or '')}"
        for s in sources)])
    words = _known_words(everything)

    lines = _lines(answer)
    all_marks = [int(n) for line in lines for part in line.parts for n in _MARK.findall(part)]
    found = []
    for line in lines:
        if line.kind == "code":
            found += [Problem(part, _NO_COMMAND) for part in line.parts
                      if not _code_allowed(part, sources)]
        if line.kind == "heading":
            reason = _heading_problem(line, facts.values(), asked)
            if reason:
                found.append(Problem(line.lead, reason))
        if line.kind not in ("text", "table"):
            continue
        around = [part for other in lines if other.block == line.block
                  and (other.kind == line.kind == "table" or other is line)
                  for part in other.parts]
        for part in line.parts:
            checked = part
            if line.kind == "table" and _labelled(lines, line):
                checked = re.sub(r"^\s*\|[^|]*", "", part)  # the writer's own row label
            reason = _why_not(checked, _marks_for(part, around) or all_marks, known, facts,
                              asked, words, everything, sources)
            if reason:
                found.append(Problem(part, reason))
    return found


def _labelled(lines: list[_Line], row: _Line) -> bool:
    """Whether the table's first column holds the writer's labels, not names."""
    head = next((other.parts[0] for other in lines
                 if other.kind == "head" and other.block == row.block), "")
    first = head.strip().strip("|").split("|")[0].strip(" *_").casefold()
    return bool(head) and all(
        part.strip() in _LABEL_COLUMNS for part in re.split(r"/|&|\band\b|\bor\b", first))


def _marks_for(part: str, around: list[str]) -> list[int]:
    """The pages a sentence rests on: its own marks, else the next ones in its
    paragraph (or table), else the ones before it."""
    own = _MARK.findall(part)
    at = around.index(part)
    for other in ([] if own else [*around[at + 1:], *reversed(around[:at])]):
        own = _MARK.findall(other)
        if own:
            break
    return [int(n) for n in own]


def _why_not(part, marks, known, facts, asked, words, everything, sources) -> str:
    if any(int(n) not in known for n in _MARK.findall(part)):
        return "it cites a page that does not exist"
    for code in _CODE_SPAN.findall(part):
        if not _span_allowed(code, sources):
            return "no page gives this command or address"
    text = _MARK.sub("", _strip_code(part))
    pages = [facts[n] for n in marks if n in facts]
    for match in _NUMBER.finditer(text):
        percent = text[match.end():].lstrip().startswith(("%", "percent")) or (
            "." in match[0] and text[:match.start()][-1:] in ("$", "€", "£"))  # $5.5, $5.50
        if not any(p.has_number(match[0], percent) for p in (*pages, asked)):
            return f"{match[0].strip()} is not in the pages it cites" if pages else (
                "it states a number and cites no page")
    for before, after in _DATED_MONTH.findall(text):
        if (before or after).islower():
            continue  # "the best 3 may win"
        month = _MONTH_OF[(before or after).lower()]
        if not any(month in p.months for p in (*pages, asked)):
            return f"{(before or after)} is not in the pages it cites"
    label = set()
    if part.lstrip().startswith("|"):  # "Connection Model": the writer's own row label
        cell = text.strip().strip("|").split("|")[0]
        row = re.findall(r"[^\W_]+", _plain(cell))
        if any(len(word) > 3 and _has_word(word, words) for word in row):
            label = set(_NAME.findall(cell))
    for name in _names(text):
        if name in label:
            continue
        parts = re.findall(r"[^\W_]+", _plain(name))
        if not all(_has_word(word, words) for word in parts) and (
                web_search.normal(name) not in _spelled_out(text, everything)) and (
                not _is_short_for(name, everything)):
            return f"{name} is in none of the pages"
    return ""


def _has_word(word: str, words: set[str]) -> bool:
    """The word, or its plain singular or plural."""
    return bool({word, word.removesuffix("s"), f"{word}s"} & words) or len(word) == 1


# --- removing and showing -----------------------------------------------------

def about(question: str, sources: list[Source]) -> list[Source]:
    """The pages that name what the question names; all of them if it names nothing."""
    asked = {word for name in _names(question) for word in re.findall(r"[^\W_]+", _plain(name))}
    enough = min(2, len(asked))
    return [s for s in sources
            if len(asked & set(re.findall(r"[^\W_]+", _plain(f"{s.title} {s.text}")))) >= enough]


_ANNOUNCES = re.compile(r":[*_]*(?:\s*\[\d+\])*$")


def _drop_lead_ins(lines: list[_Line], bad: set[str]) -> None:
    """Take out "Run this command:" when all of the block it announced goes."""
    for index, line in enumerate(lines):
        if line.kind != "text" or not line.parts or not _ANNOUNCES.search(line.parts[-1]):
            continue
        shown = [other for other in lines[index + 1:] if other.kind != "blank"]
        if not shown or shown[0].kind != "fence":
            continue
        code = []
        for other in shown[1:]:
            if other.kind != "code":
                break
            code += other.parts
        if code and all(part in bad for part in code):
            line.parts = line.parts[:-1]
            if not line.parts:
                line.kind, line.lead = "blank", ""


def without(answer: str, found: list[Problem]) -> str:
    """The answer without these sentences, and without what that leaves empty."""
    bad = {problem.sentence for problem in found}
    lines = _lines(answer)
    _drop_lead_ins(lines, bad)
    kept = []
    for line in lines:
        parts = [part for part in line.parts if part not in bad]
        if line.parts and not parts or line.kind == "heading" and line.lead in bad:
            continue
        kept.append(_Line(line.kind, line.lead, parts, line.block))
    return _joined(kept)


def _joined(kept: list[_Line]) -> str:
    while True:
        smaller = [line for index, line in enumerate(kept) if not _empty(kept, index)]
        if len(smaller) == len(kept):
            break
        kept = smaller
    text = "\n".join(line.text() for line in kept)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _empty(lines: list[_Line], index: int) -> bool:
    """A heading, lead-in, table head or code fence with nothing left under it."""
    line = lines[index]
    after = next((other for other in lines[index + 1:] if other.kind != "blank"), None)
    if line.kind == "heading":
        level = len(line.lead.split()[0])
        return after is None or (
            after.kind == "heading" and len(after.lead.split()[0]) <= level)
    if line.kind == "rule":
        return after is None or after.kind != "table"
    if line.kind == "head":
        return after is None or after.kind != "rule"
    if line.kind == "fence":  # an opening fence right before its closing one
        fences = [n for n, other in enumerate(lines) if other.kind == "fence"]
        at = fences.index(index)
        pair = fences[at + 1] if at % 2 == 0 and at + 1 < len(fences) else (
            fences[at - 1] if at % 2 else None)
        return pair is None or abs(pair - index) == 1
    if line.kind == "text" and line.parts and re.search(
            r":[*_]*(?:\s*\[\d+\])*$", line.parts[-1]):
        return after is None or after.kind == "heading"
    return False


def parts(answer: str) -> list[str]:
    """What the correcting call may change, numbered from 1: the headings,
    sentences, table rows and code lines, as `problems` names them."""
    return [part for line in _lines(answer)
            for part in ([line.lead] if line.kind == "heading" else line.parts)]


def replaced(answer: str, fixes: dict[int, str]) -> str:
    """The answer with these numbered parts reworded, or taken out if empty. A
    fix that would change what kind of line it is on is ignored."""
    lines, number, kept = _lines(answer), 0, []
    for line in lines:
        if line.kind == "heading":
            number += 1
            fixed = " ".join(fixes.get(number, line.lead).split())
            if not fixed:
                continue
            line.lead = fixed if _HEADING.match(fixed) else line.lead
        elif line.parts:
            now = []
            for part in line.parts:
                number += 1
                fixed = fixes.get(number, part)
                if line.kind != "code":
                    fixed = " ".join(fixed.split())
                if fixed and (line.kind in ("table", "head") and not fixed.startswith("|")
                              or line.kind == "code" and "\n" in fixed):
                    fixed = part
                if line.kind == "text" and line.lead and not now:
                    fixed = fixed.removeprefix(line.lead.strip()).lstrip()
                now.append(fixed)
            line.parts = [part for part in now if part]
            if not line.parts:
                continue
        kept.append(line)
    return _joined(kept)


# --- the latest version ---------------------------------------------------------

_LATEST = re.compile(r"(?i)\b(?:latest|newest|current|most recent)\b")
_NEXT = re.compile(r"\b(?i:successor|(?:succeeded|superseded|replaced) by)[\s:|*]*(?i:the\s+)?"
                   r"(?P<family>[a-z]?[A-Z][A-Za-z .-]{0,30}?)(?P<number>\d+(?:\.\d+)*)"
                   r"(?P<rest>(?: [A-Z][a-z]+){0,2})")


def newer(answer: str, sources: list[Source], question: str) -> str:
    """What a page names as the successor of the version the answer gives as the
    latest, or "". The answer may have been written from pages about an old one."""
    if not _LATEST.search(question):
        return ""
    text = _MARK.sub("", answer)
    for source in sources:
        for match in _NEXT.finditer(source.text):
            given = re.findall(
                rf"(?i)(?<!\w){re.escape(match['family'])}(\d+(?:\.\d+)*)", text)
            number = _version(match["number"])
            if given and max(map(_version, given)) < number:
                return f"{match['family']}{match['number']}{match['rest']}"
    return ""


def _version(number: str) -> tuple[int, ...]:
    return tuple(int(n) for n in number.split("."))


def marks(text: str) -> list[int]:
    return [int(n) for n in _MARK.findall(text)]


def statements(answer: str) -> list[str]:
    """The sentences, list items and table rows, as `problems` names them."""
    return [part for line in _lines(answer) if line.kind in ("text", "table")
            for part in line.parts]


def cites(answer: str, sources: list[Source]) -> bool:
    known = {source.n for source in sources}
    return any(n in known for n in marks(answer))


def _clean(text: str) -> str:
    """Prose with nothing that could become a link, an image or HTML."""
    text = re.sub(r"\[([^\]\n]*)\]\([^)\n]*\)", lambda m: (
        f"[{m[1]}]" if m[1].isdigit() else m[1]), text)
    text = re.sub(r"\\(?![|*_])", "", text)
    text = re.sub(r"&(?=#?\w+;)", "and", text)
    text = re.sub(r"<(?:(?i:https?|mailto|www)[^>\n]*|/?[A-Za-z!][^>\n]*)>", "", text)
    # "<" and "~" can start HTML or strike text out, but they carry a meaning.
    text = text.replace("<=", "≤")
    text = re.sub(r"<\s*(?=[$€£]?\d)", "under ", text)
    text = re.sub(r"(?<=\s)<(?=\s)", "less than", text)
    text = re.sub(r"(?<!~)~\s?(?=[$€£]?\d)", "about ", text)
    text = re.sub(r"[<~`]", "", text)
    text = re.sub(r"!+(?=\s*\[)", "", text)
    text = re.sub(r"^\s*\[[^\]\n]+\]:.*$", "", text)
    while (cleaner := web_search.clean_text(text)) != text:
        text = cleaner  # last, and until nothing changes: a removal can join a new link
    return text


def _clean_keeping_code(text: str, sources: list[Source]) -> str:
    pieces, at = [], 0
    for span in _CODE_SPAN.finditer(text):
        pieces.append(_clean_piece(text[at:span.start()]))
        pieces.append(span[0] if _span_allowed(span[1], sources) else " ")
        at = span.end()
    pieces.append(_clean_piece(text[at:]))
    return "".join(pieces)


def _clean_piece(text: str) -> str:
    """`_clean`, keeping the spaces around a piece."""
    if not text.strip():
        return text
    before = text[:len(text) - len(text.lstrip())]
    after = text[len(text.rstrip()):]
    return f"{before}{_clean(text)}{after}"


def _outside_code(pattern: re.Pattern, replace, text: str) -> str:
    """`pattern.sub(replace, text)`, leaving inline code as it is."""
    pieces, at = [], 0
    for span in _CODE_SPAN.finditer(text):
        pieces += [pattern.sub(replace, text[at:span.start()]), span[0]]
        at = span.end()
    return "".join([*pieces, pattern.sub(replace, text[at:])])


def render(answer: str, sources: list[Source], trusted, dated: bool) -> str:
    """The reply to show and save: `[n]` becomes a numbered badge, in the order
    cited; the same page cited by sentences in a row gets one badge."""
    known = {source.n: source for source in sources}
    shown: dict[str, int] = {}

    def cite(match: re.Match) -> str:
        source = known.get(int(match[1]))
        if source is None:
            return ""
        number = shown.setdefault(source.url, len(shown) + 1)
        return web_search.citation(source, number, trusted, dated)

    out = []
    for line in _lines(answer):
        if line.kind == "code":
            if _code_allowed(line.parts[0], sources):
                out.append(line.parts[0])
            continue
        if line.kind == "fence":
            language = re.fullmatch(r"\s*(?:```|~~~)\s*(\w{0,12})\s*", line.lead)
            out.append(f"```{language[1] if language else ''}")
            continue
        parts = list(line.parts)
        for index in range(len(parts) - 1):
            marks = _MARK.findall(parts[index])
            if marks and marks == _MARK.findall(parts[index + 1]):
                parts[index] = _MARK.sub("", parts[index]).rstrip()
        text = _outside_code(_MARK, lambda m: m[0] if int(m[1]) in known else " ",
                             line.lead + " ".join(parts))
        text = _clean_keeping_code(text, sources)
        text = re.sub(r"(?<=\S)[ \t]+(?=[.,;:!?)](?:\s|$))", "", text)
        text = re.sub(r"(?<=\S)[ \t]{2,}", " ", text)
        out.append(_outside_code(_MARK, cite, text.rstrip()))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
