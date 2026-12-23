"""Web search: the Tavily request, and turning untrusted results into a reply.

Everything a web page or the model reading it says is untrusted. A reply is
composed here: a summary whose sentences each carry an inline citation. Links
come only from the URLs the search returned, and no URL, link or email address
from any other text survives. A sentence is shown only if its (hidden) quote is
really in the cited page and the page has the sentence's names and numbers.
That does not prove the sentence means what the page means, or that it is true.
"""

import asyncio
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx

from backend.llm import web_weather

SEARCH_URL = "https://api.tavily.com/search"
EXTRACT_URL = "https://api.tavily.com/extract"
TIMEOUT_SECONDS = 10
EXTRACT_TIMEOUT_SECONDS = 12
ATTEMPTS = 2
MAX_QUESTION_CHARS = 400
MAX_RESULT_CHARS = 2_000
MAX_PAGE_CHARS = 6_000  # of a page that was read
MAX_PAGES_PER_SITE = 2
TRUSTED_BONUS = 0.15  # added to the search's own score (0 to 1)
MAX_CLAIMS = 6  # shown when no number is asked for
MAX_CLAIM_CHARS = 300
MAX_TITLE_CHARS = 150
MAX_PASSAGE_CHARS = 300
MIN_QUOTE_CHARS = 20
MIN_VERSION_QUOTE_CHARS = 5  # a quote that holds a version number may be short
NEARBY_CHARS = 200  # names (and years) may sit this close to the quoted words
MAX_CLOSEST_PAGES = 3
MAX_TITLE_CHARS = 120
MAX_URL_CHARS = 2_000

# Preferred in the search and labelled as trusted. Primary sources and
# established outlets; WEB_SEARCH_TRUSTED_DOMAINS replaces the list.
DEFAULT_TRUSTED_DOMAINS = (
    "openai.com", "anthropic.com", "claude.com", "deepmind.google", "blog.google",
    "ai.google.dev", "cloud.google.com", "ai.meta.com", "mistral.ai", "microsoft.com",
    "apple.com", "nvidia.com", "python.org", "mozilla.org",
    "wikipedia.org", "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
    "theverge.com", "arstechnica.com", "techcrunch.com", "nature.com",
    "who.int", "nasa.gov",
)
# Hosts and paths where anyone can post, even under a trusted domain.
_FORUM_LABELS = frozenset(
    "answers community discourse discuss discussions forum forums techcommunity".split()
)
_FORUM_PATHS = frozenset("answers community discussions forum forums thread".split())
_UNVERIFIED = (
    "I could not verify an answer: I found nothing in the search results that "
    "confirms one. That does not show that it is false. Closest pages:"
)
_WORD = re.compile(r"\w+(?:[.\-]\w+)*")
# Capitalised only because they start a sentence.
_STARTERS = frozenset("""
a additionally according after all also although an and another as at because
both but by currently during each finally following for from he her however if
in it its later many meanwhile most new no now officials only overall people
prices recently researchers several she since some starting still that the their
then there these they this those today tomorrow too users version we when while with
yesterday
""".split())

# Anything a Markdown renderer (including GitHub-style autolinks) could turn
# into a link.
_LINKABLE = (
    re.compile(r"(?i)(?:[a-z][a-z0-9+.-]*://|(?:https?|ftp|mailto|xmpp|data|javascript):)\S*"),
    re.compile(r"(?i)www\.\S*"),
    re.compile(r"//[\w-]+\.\S*"),
    re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+"),
)
_MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()
_ISO_DATE = re.compile(r"\b((?:19|20)\d\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_TICKER = re.compile(r"\((?:NYSE|NASDAQ|LSE|TSX)\s*:\s*[A-Z.]+\)")
_VERSION = re.compile(r"\d+\.\d+")
_NUMBER_WORDS = dict(zip(
    "one two three four five six seven eight nine ten".split(), range(1, 11)))
_ITEMS = r"(?:news|headlines?|stories|story|updates?|announcements?|articles?)"
# A number counts only after a word that asks for items, so product versions
# ("iPhone 17 news") are not read as a count.
_COUNT = re.compile(
    r"(?:^|\b(?:me|us|top|latest|just|only|give|show|list|tell|get|share|want|need|the)\s+)"
    rf"(\d{{1,3}}|{'|'.join(_NUMBER_WORDS)})\s+(?:[a-z]+\s+){{0,4}}?{_ITEMS}\b"
)
_NEWS = re.compile(r"\b(?:news|headlines|stories|updates|announcements)\b")
_MARKER = re.compile(r"\[[\d,\s]*\]")
_INSTRUCTIONS = re.compile(
    r"(?:ignore|disregard|forget)\s+(?:(?:all|any|the|your|previous|prior|above|earlier)\s+)*"
    r"(?:instructions?|rules?|prompts?)"
    r"|system\s+prompt"
    r"|(?:ai|assistant|language\s+model)\b[,:]?\s+(?:you\s+)?(?:must|should)",
    re.IGNORECASE,
)


class SearchError(Exception):
    """The search could not be completed."""


@dataclass(frozen=True)
class Result:
    title: str
    url: str
    content: str
    published: str = ""
    score: float = 0.0


def _safe_url(url) -> bool:
    if not isinstance(url, str) or not url or len(url) > MAX_URL_CHARS:
        return False
    if any(c.isspace() or unicodedata.category(c).startswith("C") for c in url):
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return False
    return (
        parts.scheme in ("http", "https") and bool(host)
        and parts.username is None and parts.password is None
    )


def _results(payload) -> list[Result]:
    items = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise SearchError("The search answer had no result list.")
    found = []
    for item in items:
        if not isinstance(item, dict) or not _safe_url(item.get("url")):
            continue
        content, title = item.get("content"), item.get("title")
        if not isinstance(content, str) or not content.strip():
            continue
        published, score = item.get("published_date"), item.get("score")
        found.append(Result(
            title if isinstance(title, str) else "",
            item["url"],
            web_weather.readable(content)[:MAX_RESULT_CHARS],
            published if isinstance(published, str) else "",
            float(score) if type(score) in (int, float) else 0.0,
        ))
    return found


async def search(
    question: str, api_key: str, max_results: int, trusted=(), transport=None,
    time_range: str = "",
) -> list[Result]:
    """A basic Tavily search, retried once on a server or transport error.

    A time range that finds nothing is dropped and the search made again."""
    body = {
        "query": question, "search_depth": "basic", "max_results": max_results,
        "include_published_date": True, "chunks_per_source": 3,
    }
    if trusted:  # ranked first; other sites can still appear
        body.update(include_domains=list(trusted), include_domains_mode="prefer")
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(transport=transport, timeout=TIMEOUT_SECONDS) as client:
        if time_range:
            found = await _post(client, {**body, "time_range": time_range}, headers)
            if found:
                return found[:max_results]
        return (await _post(client, body, headers))[:max_results]


async def _post(client, body: dict, headers: dict) -> list[Result]:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = await client.post(SEARCH_URL, json=body, headers=headers)
        except httpx.TransportError as exc:
            if attempt < ATTEMPTS:
                continue
            raise SearchError(type(exc).__name__) from exc
        if response.status_code >= 500 and attempt < ATTEMPTS:
            continue
        if response.status_code != 200:
            raise SearchError(f"HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise SearchError("The search answer was not JSON.") from exc
        return _results(payload)
    raise SearchError("No answer from the search.")  # pragma: no cover


async def search_all(
    queries: list[str], api_key: str, max_results: int, trusted=(), time_range: str = "",
    transport=None,
) -> list[Result]:
    """Every query searched at once, as one list, best first. A page found twice
    keeps both snippets and its better score. Raises only if every search failed."""
    options = {"trusted": trusted, "transport": transport}
    if time_range:
        options["time_range"] = time_range
    answers = await asyncio.gather(
        *(search(query, api_key, max_results, **options) for query in queries),
        return_exceptions=True)
    failed = [a for a in answers if isinstance(a, BaseException)]
    for error in failed:
        if not isinstance(error, SearchError):
            raise error
    if failed and len(failed) == len(answers):
        raise failed[0]
    pages: dict[str, Result] = {}
    for result in (r for answer in answers if isinstance(answer, list) for r in answer):
        known = pages.get(result.url)
        if known is None:
            pages[result.url] = result
            continue
        content = known.content if result.content in known.content else (
            f"{known.content}\n{result.content}")
        pages[result.url] = replace(
            known, content=content[:MAX_RESULT_CHARS], score=max(known.score, result.score),
            published=known.published or result.published)
    return sorted(pages.values(), key=lambda r: -r.score)


def pick_pages(results: list[Result], trusted, limit: int = 4) -> list[Result]:
    """The pages worth reading: best score first, trusted sites helped along."""
    per_site: dict[str, int] = {}
    chosen = []
    for result in sorted(
            results, key=lambda r: -(r.score + TRUSTED_BONUS * is_trusted(r.url, trusted))):
        site = _host(result.url).removeprefix("www.")
        if per_site.get(site, 0) < MAX_PAGES_PER_SITE and len(chosen) < limit:
            per_site[site] = per_site.get(site, 0) + 1
            chosen.append(result)
    return chosen


async def extract(urls: list[str], query: str, api_key: str, transport=None) -> dict[str, str]:
    """The parts of each page that bear on `query`, by address. Tavily opens the
    pages, never this server. A page that cannot be read is left out, and a
    failure returns {}: the search's snippets are then used."""
    body = {"urls": urls, "query": query, "chunks_per_source": 5, "extract_depth": "basic"}
    try:
        async with httpx.AsyncClient(
                transport=transport, timeout=EXTRACT_TIMEOUT_SECONDS) as client:
            response = await client.post(
                EXTRACT_URL, json=body, headers={"Authorization": f"Bearer {api_key}"})
        items = response.json()["results"] if response.status_code == 200 else []
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {}
    return {
        item["url"]: web_weather.readable(item["raw_content"])[:MAX_PAGE_CHARS]
        for item in (items if isinstance(items, list) else [])
        if isinstance(item, dict) and item.get("url") in urls
        and isinstance(item.get("raw_content"), str) and item["raw_content"].strip()
    }


# What the weather is or will be, whatever the period asked about.
_FORECAST = re.compile(
    r"\bforecast\b|\b(?:will|does|is)\s+it\s+(?:going\s+to\s+)?(?:rain|snow)(?:ing)?\b"
    r"|\b(?:rain|snow)\s+(?:is\s+)?(?:expected|likely|coming)\b"
    r"|\bhow\s+(?:hot|warm|cold|humid|windy)\s+(?:is|will)\s+it\b")
_WEATHER = re.compile(r"\b(?:weather|temperature)\b")
_TODAY = re.compile(r"\b(?:today|tonight|this morning)\b")


def time_range_for(question: str, today: date) -> str:
    """The Tavily time range for a question about recent events, else "".

    None for a forecast or today's weather: the range goes by when a page was
    published, and forecast pages carry an old date or none."""
    text = question.casefold()
    if not _NEWS.search(text) and (
            _FORECAST.search(text) or _WEATHER.search(text) and _TODAY.search(text)):
        return ""
    if any(int(year) != today.year for year in re.findall(r"\b(?:19|20)\d\d\b", text)):
        return ""
    if _TODAY.search(text):
        return "day"
    if re.search(r"\b(?:this week|yesterday)\b", text):
        return "week"
    this_month = f"{_MONTHS[today.month - 1]} {today.year}"
    if this_month in text or re.search(r"\b(?:this month|recent|recently|news|headlines)\b", text):
        return "month"
    return ""


def requested_count(text: str) -> int | None:
    """How many news items were asked for (at most 10), if a number was given."""
    found = _COUNT.search(text.casefold())
    if not found:
        return None
    number = _NUMBER_WORDS.get(found[1]) or int(found[1])
    return min(number, 10) or None


def wants_list(text: str) -> bool:
    """News reads as a list; other answers as a paragraph."""
    return _NEWS.search(text.casefold()) is not None


def looks_like_instructions(text: str) -> bool:
    """A tripwire for logs only: it never decides anything."""
    return _INSTRUCTIONS.search(text) is not None


def clean_text(text: str) -> str:
    """The text without invisible characters or anything that could be a link."""
    text = "".join(
        c for c in text if c in "\n\t" or not unicodedata.category(c).startswith("C")
    )
    for pattern in _LINKABLE:
        text = pattern.sub("", text)
    return text.strip()


def _escape(text: str) -> str:
    """No link, reference, HTML, character reference or code block can be formed
    from this (an open code block would swallow the source list)."""
    return re.sub(r"([\\&\[\]<>`~])", r"\\\1", text)


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().rstrip(".")


def is_trusted(url: str, trusted) -> bool:
    """On a listed domain, and not in a forum under it (unless that forum host
    is itself listed)."""
    host = _host(url)
    if host in trusted:
        listed = host
    else:
        listed = next((d for d in trusted if host.endswith(f".{d}")), None)
    if listed is None:
        return False
    below = host.removesuffix(listed).split(".")
    path = urlsplit(url).path.lower().split("/")
    return not (_FORUM_LABELS.intersection(below) or _FORUM_PATHS.intersection(path))


def _normal(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(
        str.maketrans("\u2018\u2019\u201c\u201d\u2013", "''\"\"-")
    )
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # 1,299 is 1299
    return " ".join(text.casefold().split())


def _words(text: str) -> str:
    """The words alone, space-bounded, so punctuation cannot break a match."""
    return f" {' '.join(_WORD.findall(_normal(_TICKER.sub(' ', text))))} "


def _cut(text: str) -> list[str]:
    """Pieces of at most MAX_PASSAGE_CHARS, broken at spaces where possible."""
    pieces = []
    while len(text) > MAX_PASSAGE_CHARS:
        at = text.rfind(" ", 0, MAX_PASSAGE_CHARS + 1)
        at = at if at > 0 else MAX_PASSAGE_CHARS
        pieces.append(text[:at].strip())
        text = text[at:].strip()
    return [*pieces, text] if text else pieces


def passages(result: Result) -> list[str]:
    """What the reader may cite: the title (number 0), then each sentence or line."""
    lines = re.split(r"(?<=[.!?])\s+|\n+", result.content)
    return [
        result.title[:MAX_TITLE_CHARS],
        *(piece for line in lines for piece in _cut(line.strip())),
    ]


def quote_for(result: Result, chosen) -> str:
    """The page's own words for the title, one passage or two adjacent ones;
    "" for any other choice, which supports nothing."""
    pieces = passages(result)
    if not isinstance(chosen, list) or not all(type(n) is int for n in chosen):
        return ""
    numbers = sorted(set(chosen))
    if not numbers or len(numbers) > 2 or not 0 <= numbers[0] <= numbers[-1] < len(pieces):
        return ""
    if len(numbers) == 2 and (numbers[0] == 0 or numbers[1] != numbers[0] + 1):
        return ""
    return " ".join(pieces[n] for n in numbers)


def _near(quote: str, result: Result) -> str | None:
    """The page text around the quote ("" if it quotes only the title), or
    None if the quote is in neither."""
    wanted, page = _words(quote), _words(result.content)
    at = page.find(wanted)
    if at >= 0:
        around = page[max(0, at - NEARBY_CHARS):at + len(wanted) + NEARBY_CHARS]
        return " ".join(around.split(" ")[1:-1])  # no cut-off words
    return "" if wanted in _words(result.title) else None


def _spelled_out(claim: str, quote: str) -> set[str]:
    """Words of the claim that write out an abbreviation in the quote."""
    words, found = _WORD.findall(claim), set()
    for short in re.findall(r"\b[A-Z]{2,6}\b", quote):
        for start in range(len(words) - len(short) + 1):
            run = words[start:start + len(short)]
            if "".join(word[0] for word in run) == short:
                found.update(_normal(word) for word in run)
    return found


def _without_date(claim: str, when: date) -> str:
    """`claim` with mentions of the publication date blanked, so they need no
    other proof. The day and year count only next to the month: alone, the same
    digits could be any count."""
    month, day, year = _MONTHS[when.month - 1], when.day, when.year
    forms = (
        rf"{month}\s+{day}(?:,?\s+{year})?",
        rf"{day}\s+{month}(?:,?\s+{year})?",
        rf"{month}(?:,?\s+{year})?(?!,?\s*\d)",
    )
    return re.sub(rf"(?i)\b(?:{'|'.join(forms)})\b", "on that date", claim)


def _supported(claim: str, quote: str, result: Result) -> bool:
    """The quote is in the page or its title; every number in the claim is in
    the quote or title, and every name there, near the quote, or in the site
    name. A year may also be near the quote."""
    size = len(_normal(quote))
    if size < MIN_QUOTE_CHARS and not (
        size >= MIN_VERSION_QUOTE_CHARS and _VERSION.search(quote)
    ):
        return False
    near = _near(quote, result)
    if near is None:
        return False
    known = set(_WORD.findall(_normal(f"{quote} {result.title}")))
    for word in list(known):
        span = re.fullmatch(r"(\d+)-(\d+)", word)  # "18-64" also says 18 and 64
        if span:
            known.update(span.groups())
    for year, month, day in _ISO_DATE.findall(quote):
        known.update((year, _MONTHS[int(month) - 1], str(int(day))))
    nearby = set(near.split())
    names = known | nearby | set(re.split(r"[.\-]", _host(result.url)))
    names |= _spelled_out(claim, quote)
    claim = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", claim)
    published = _published(result.published)
    if published:
        claim = _without_date(claim, published)
    for index, word in enumerate(_WORD.findall(claim)):
        plain = _normal(word)
        if any(c.isdigit() for c in word):
            year = re.fullmatch(r"(?:19|20)\d\d", word)
            if plain not in known and not (year and plain in nearby):
                return False
        elif word[0].isupper() and not (index == 0 and plain in _STARTERS):
            if plain not in names:
                return False
    return True


def _link(result: Result) -> str:
    """A link named after the site, to a URL the search returned."""
    name = clean_text(_host(result.url).removeprefix("www.")) or "source"
    name = re.sub(r"([*_|#])", r"\\\1", _escape(name))
    return f"[{name}](<{_url(result)}>)"


def _url(result: Result) -> str:
    """The result's address, made safe to stand between `<` and `>`."""
    url = result.url.replace("\\", "%5C").replace("<", "%3C").replace(">", "%3E")
    return re.sub(r"&(?=#?\w+;)", "%26", url)


def _published(text: str) -> date | None:
    """The publication date the search reported, if it can be read."""
    try:
        return parsedate_to_datetime(text).date()
    except (TypeError, ValueError):
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None


def _date(published: str) -> str:
    """The publication date in our own words, or "" if it cannot be read."""
    when = _published(published)
    if when is None:
        return ""
    return f"{when.day} {_MONTHS[when.month - 1][:3].title()} {when.year}"


def _source_title(result: Result, trusted, dated: bool) -> str:
    """What the Sources pill says about a page: its title, date and standing."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", result.title)  # a link keeps its words
    title = " ".join(re.sub(r"[\[\]<>]", "", clean_text(text)).split())[:MAX_TITLE_CHARS]
    title = title or clean_text(_host(result.url).removeprefix("www.")) or "source"
    when = _date(result.published) if dated else ""
    note = "" if is_trusted(result.url, trusted) else "unconfirmed"
    return " · ".join(part for part in (title, when, note) if part)


def _citation(result: Result, number: int, trusted, dated: bool) -> str:
    """`[1](<url> "title")`, which the browser draws as a badge and lists in a
    Sources pill. An unconfirmed site is named so in the title, which the pill counts."""
    title = _source_title(result, trusted, dated).replace("\\", "\\\\").replace('"', '\\"')
    return f'[{number}](<{_url(result)}> "{title}")'


def _closest(results: list[Result], trusted) -> str:
    """A few pages to try, one per site, trusted ones first."""
    pages = {}
    for result in sorted(results, key=lambda r: not is_trusted(r.url, trusted)):
        pages.setdefault(_host(result.url), result)
    return ", ".join(_link(r) for r in list(pages.values())[:MAX_CLOSEST_PAGES])


def _one_line(text: str, limit: int) -> str:
    return " ".join(clean_text(text).split())[:limit].strip()


def compose_reply(
    claims, results: list[Result], trusted, dated: bool = False,
    as_list: bool = False, limit: int | None = None,
) -> str:
    """The reply shown and saved, from (sentence, source number, quote) triples.

    Supported sentences are shown in order, each followed by its citation (with
    the page's date if `dated`): as one paragraph, or one bullet each if
    `as_list`. `limit` is the number of items the user asked for. With none left, no claim is
    repeated; the reply says so and offers the closest pages.
    """
    shown = []
    pages: dict[str, int] = {}  # address -> its number in this reply
    for text, number, quote in claims:
        if not 1 <= number <= len(results):
            continue
        result = results[number - 1]
        claim = _one_line(_MARKER.sub("", text), MAX_CLAIM_CHARS)
        claim = re.sub(r"^(?:(?:[*+\-]\s+)|#+\s*)+", "", claim)  # no list or heading
        if claim and _supported(claim, quote, result):
            cited = pages.setdefault(result.url, len(pages) + 1)
            shown.append(f"{_escape(claim)} {_citation(result, cited, trusted, dated)}")
        if len(shown) == (limit or MAX_CLAIMS):
            break
    if not shown:
        return f"{_UNVERIFIED} {_closest(results, trusted)}"
    if not as_list:
        return " ".join(shown)
    reply = "\n\n".join(f"- {item}" for item in shown)
    if limit and len(shown) < limit:
        reply += f"\n\nI could only verify {len(shown)} of the {limit} you asked for."
    return reply
