"""Web search: the Tavily request, and turning untrusted results into a reply.

Everything a web page or the model reading it says is untrusted. A reply is
composed here: a summary whose sentences each carry an inline citation. Links
come only from the URLs the search returned, and no URL, link or email address
from any other text survives. A sentence is shown only if its (hidden) quote is
really in the cited page and the page has the sentence's names and numbers.
That does not prove the sentence means what the page means, or that it is true.
"""

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

SEARCH_URL = "https://api.tavily.com/search"
TIMEOUT_SECONDS = 10
ATTEMPTS = 2
MAX_QUESTION_CHARS = 400
MAX_RESULT_CHARS = 1_500
MAX_CLAIMS = 6
MAX_CLAIM_CHARS = 300
MIN_QUOTE_CHARS = 20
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
    "I could not verify an answer to this from the search results. None of the "
    "claims on these pages has been checked:"
)
_WORD = re.compile(r"\w+(?:[.\-]\w+)*")
# Capitalised only because they start a sentence.
_STARTERS = frozenset("""
a additionally according after all also although an and another as at because
both but by currently during each finally following for from he her however if
in it its later many meanwhile most new no now officials only overall people
prices recently researchers several she since some starting still that the their
then there these they this those today tomorrow users version we when while with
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
        published = item.get("published_date")
        found.append(Result(
            title if isinstance(title, str) else "",
            item["url"],
            content[:MAX_RESULT_CHARS],
            published if isinstance(published, str) else "",
        ))
    return found


async def search(
    question: str, api_key: str, max_results: int, trusted=(), transport=None
) -> list[Result]:
    """One basic Tavily search, retried once on a server or transport error."""
    body = {
        "query": question, "search_depth": "basic", "max_results": max_results,
        "include_published_date": True,
    }
    if trusted:  # ranked first; other sites can still appear
        body.update(include_domains=list(trusted), include_domains_mode="prefer")
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(transport=transport, timeout=TIMEOUT_SECONDS) as client:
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
            return _results(payload)[:max_results]
    raise SearchError("No answer from the search.")  # pragma: no cover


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
        str.maketrans("\u2018\u2019\u201c\u201d", "''\"\"")
    )
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # 1,299 is 1299
    return " ".join(text.casefold().split())


def _supported(claim: str, quote: str, result: Result) -> bool:
    """The quote is in the page, and every name and number in the claim is in
    the quote, the page's title, or its site name."""
    wanted = _normal(quote)
    if len(wanted) < MIN_QUOTE_CHARS or wanted not in _normal(result.content):
        return False
    known = set(_WORD.findall(_normal(f"{quote} {result.title}")))
    known.update(re.split(r"[.\-]", _host(result.url)))
    claim = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", claim)
    for index, word in enumerate(_WORD.findall(claim)):
        specific = any(c.isdigit() for c in word) or (
            word[0].isupper() and not (index == 0 and word.casefold() in _STARTERS)
        )
        if specific and _normal(word) not in known:
            return False
    return True


def _link(result: Result) -> str:
    """A link named after the site, to a URL the search returned."""
    name = clean_text(_host(result.url).removeprefix("www.")) or "source"
    name = re.sub(r"([*_|#])", r"\\\1", _escape(name))
    url = result.url.replace("\\", "%5C").replace("<", "%3C").replace(">", "%3E")
    url = re.sub(r"&(?=#?\w+;)", "%26", url)
    return f"[{name}](<{url}>)"


def _citation(result: Result, trusted) -> str:
    note = "" if is_trusted(result.url, trusted) else ", unconfirmed"
    return f"\\[{_link(result)}{note}\\]"


def _one_line(text: str, limit: int) -> str:
    return " ".join(clean_text(text).split())[:limit].strip()


def compose_reply(claims, results: list[Result], trusted) -> str:
    """The reply shown and saved, from (sentence, source number, quote) triples.

    Supported sentences form one paragraph, in order, each followed by its
    citation. With none left, no claim is repeated and the pages are only
    offered for the user to check.
    """
    shown = []
    for text, number, quote in claims:
        if not 1 <= number <= len(results):
            continue
        result = results[number - 1]
        claim = _one_line(_MARKER.sub("", text), MAX_CLAIM_CHARS)
        claim = re.sub(r"^(?:(?:[*+\-]\s+)|#+\s*)+", "", claim)  # no list or heading
        if claim and _supported(claim, quote, result):
            shown.append(f"{_escape(claim)} {_citation(result, trusted)}")
        if len(shown) == MAX_CLAIMS:
            break
    if not shown:
        return f"{_UNVERIFIED} {', '.join(_link(r) for r in results)}"
    return " ".join(shown)
