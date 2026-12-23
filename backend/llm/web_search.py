"""Web search: the Tavily requests, picking pages, and naming them in a reply.

Everything a web page says is untrusted. Tavily searches and opens the pages,
never this server. The answer is written in `graph/web.py` and checked in
`web_check.py`; the links it shows are built here, only from addresses the
search returned.
"""

import asyncio
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx

from backend.llm import api_keys, web_weather

SEARCH_URL = "https://api.tavily.com/search"
EXTRACT_URL = "https://api.tavily.com/extract"
TIMEOUT_SECONDS = 10
EXTRACT_TIMEOUT_SECONDS = 6  # most take 1 to 3; the snippets do if it is slow
ATTEMPTS = 2
MAX_QUESTION_CHARS = 400
MAX_RESULT_CHARS = 2_000
MAX_PAGE_CHARS = 6_000  # of a page that was read
MAX_PAGES_PER_SITE = 2
TRUSTED_BONUS = 0.15  # added to the search's own score (0 to 1)
MAX_TITLE_CHARS = 150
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
UNVERIFIED = (
    "I couldn't find anything that confirms an answer to this. That doesn't mean "
    "it's false."
)
# Capitalised only because they start a sentence.
STARTERS = frozenset("""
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
MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()
NUMBER_WORDS = dict(zip(
    "one two three four five six seven eight nine ten".split(), range(1, 11)))
_ITEMS = r"(?:news|headlines?|stories|story|updates?|announcements?|articles?)"
# A number counts only after a word that asks for items, so product versions
# ("iPhone 17 news") are not read as a count.
_COUNT = re.compile(
    r"(?:^|\b(?:me|us|top|latest|just|only|give|show|list|tell|get|share|want|need|the)\s+)"
    rf"(\d{{1,3}}|{'|'.join(NUMBER_WORDS)})\s+(?:[a-z]+\s+){{0,4}}?{_ITEMS}\b"
)
_NEWS = re.compile(r"\b(?:news|headlines|stories|updates|announcements)\b")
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
    async with httpx.AsyncClient(transport=transport, timeout=TIMEOUT_SECONDS) as client:
        if time_range:
            found = await _post(client, {**body, "time_range": time_range}, api_key)
            if found:
                return found[:max_results]
        return (await _post(client, body, api_key))[:max_results]


# What each refusal means for the key, and how long it is no use: too many
# requests, the plan's credits used up (they come back monthly), a wrong key.
_REFUSED = {429: 60, 432: 3600, 433: 3600, 401: 3600, 403: 3600}


def keys_for(api_key: str) -> list[tuple[str, str]]:
    """The key, and the spare ones if it is one of this app's settings."""
    keys = api_keys.from_env("TAVILY_API_KEY")
    return keys if api_key in dict(keys).values() else [("TAVILY_API_KEY", api_key)]


async def _send(client, url: str, body: dict, api_key: str) -> httpx.Response:
    """The answer of the first key that is not refused, else the last refusal."""
    for setting, key in api_keys.in_order(keys_for(api_key)):
        response = await client.post(url, json=body, headers={"Authorization": f"Bearer {key}"})
        if response.status_code not in _REFUSED:
            break
        api_keys.rest(setting, key, _REFUSED[response.status_code],
                      f"HTTP {response.status_code}")
    return response


async def _post(client, body: dict, api_key: str) -> list[Result]:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = await _send(client, SEARCH_URL, body, api_key)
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
            response = await _send(client, EXTRACT_URL, body, api_key)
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
    this_month = f"{MONTHS[today.month - 1]} {today.year}"
    if this_month in text or re.search(r"\b(?:this month|recent|recently|news|headlines)\b", text):
        return "month"
    return ""


def requested_count(text: str) -> int | None:
    """How many news items were asked for (at most 10), if a number was given."""
    found = _COUNT.search(text.casefold())
    if not found:
        return None
    number = NUMBER_WORDS.get(found[1]) or int(found[1])
    return min(number, 10) or None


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


def normal(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(
        str.maketrans("\u2018\u2019\u201c\u201d\u2013", "''\"\"-")
    )
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # 1,299 is 1299
    return " ".join(text.casefold().split())


def link(result: Result) -> str:
    """A link named after the site, to a URL the search returned."""
    name = clean_text(_host(result.url).removeprefix("www.")) or "source"
    name = re.sub(r"([\\&\[\]<>`~*_|#])", r"\\\1", name)
    return f"[{name}](<{_url(result)}>)"


def _url(result: Result) -> str:
    """The result's address, made safe to stand between `<` and `>`."""
    url = result.url.replace("\\", "%5C").replace("<", "%3C").replace(">", "%3E")
    url = url.replace("|", "%7C")  # it would end a table cell
    return re.sub(r"&(?=#?\w+;)", "%26", url)


def published_on(text: str) -> date | None:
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
    when = published_on(published)
    if when is None:
        return ""
    return f"{when.day} {MONTHS[when.month - 1][:3].title()} {when.year}"


def _source_title(result: Result, trusted, dated: bool) -> str:
    """What the Sources pill says about a page: its title, date and standing."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", result.title)  # a link keeps its words
    title = " ".join(re.sub(r"[\[\]<>]", "", clean_text(text)).split())[:MAX_TITLE_CHARS]
    title = re.sub(r"\s*\|\s*", " - ", title).strip(" -")  # a bar would end a table cell
    title = title or clean_text(_host(result.url).removeprefix("www.")) or "source"
    when = _date(result.published) if dated else ""
    note = "" if is_trusted(result.url, trusted) else "unconfirmed"
    return " · ".join(part for part in (title, when, note) if part)


def citation(result: Result, number: int, trusted, dated: bool) -> str:
    """`[1](<url> "title")`, which the browser draws as a badge and lists in a
    Sources pill. An unconfirmed site is named so in the title, which the pill counts."""
    title = _source_title(result, trusted, dated).replace("\\", "\\\\").replace('"', '\\"')
    return f'[{number}](<{_url(result)}> "{title}")'


def closest(results, trusted) -> str:
    """A few pages to try, one per site, trusted ones first."""
    pages = {}
    for result in sorted(results, key=lambda r: not is_trusted(r.url, trusted)):
        pages.setdefault(_host(result.url), result)
    links = ", ".join(link(r) for r in list(pages.values())[:MAX_CLOSEST_PAGES])
    return f"The closest pages I found: {links}" if links else ""
