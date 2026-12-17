"""Fetch and parse news feeds (RSS 2.0 and Atom) for the news worker.

A feed is untrusted: a failure of any kind (HTML, a huge body, hostile XML, a
timeout, a redirect to another scheme) gives an empty list, and only counts,
status codes and ``type(exc).__name__`` are logged, never feed text or URLs.
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlsplit

import httpx
from defusedxml import ElementTree

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 3
TIMEOUT_SECONDS = 10
USER_AGENT = "luma-news/1.0"
_ATOM = "{http://www.w3.org/2005/Atom}"
_CONTENT = "{http://purl.org/rss/1.0/modules/content/}"
_DROPPED_BLOCKS = re.compile(r"<(script|style)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_TAGS = re.compile(r"<[^>]*>")


@dataclass(frozen=True)
class NewsItem:
    source: str
    url: str
    title: str
    text: str
    published_at: int  # unix seconds, 0 = unknown


def _http(url: str) -> bool:
    parts = urlsplit(url or "")
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def plain_text(raw: str | None) -> str:
    """Readable text from feed HTML, which may be escaped once or twice."""
    text = raw or ""
    if "&lt;" in text:
        text = html.unescape(text)
    text = _TAGS.sub(" ", _DROPPED_BLOCKS.sub(" ", text))
    return " ".join(html.unescape(text).split())


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip()


def _timestamp(raw: str | None) -> int:
    raw = (raw or "").strip()
    if not raw:
        return 0
    try:
        moment = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        try:
            moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return 0
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return max(int(moment.timestamp()), 0)


def _text_of(element, *names: str) -> str:
    for name in names:
        child = element.find(name)
        if child is not None and (child.text or "").strip():
            return child.text
    return ""


def _atom_link(entry) -> str:
    links = entry.findall(f"{_ATOM}link")
    for link in links:
        if link.get("rel", "alternate") == "alternate" and link.get("href"):
            return link.get("href").strip()
    return ""


def parse_feed(xml: bytes, source: str, *, max_items: int = 30, max_text_chars: int = 4000,
               prefix_title: bool = False) -> list[NewsItem]:
    """Items of an RSS 2.0 or Atom document; `source` names the feed if it has no title.

    `prefix_title` makes each title `<feed title>: <entry title>` (GitHub's
    release entries are only a version number). Raises on malformed or hostile XML.
    """
    root = ElementTree.fromstring(xml, forbid_dtd=True)
    if root.tag == f"{_ATOM}feed":
        feed_title = " ".join(_text_of(root, f"{_ATOM}title").split()) or source
        entries = root.findall(f"{_ATOM}entry")
    elif root.tag == "rss":
        channel = root.find("channel")
        if channel is None:
            return []
        feed_title = " ".join(_text_of(channel, "title").split()) or source
        entries = channel.findall("item")
    else:
        return []

    items = []
    for entry in entries:
        if root.tag == "rss":
            title = _text_of(entry, "title")
            url = _text_of(entry, "link").strip()
            body = _text_of(entry, f"{_CONTENT}encoded", "description")
            when = _text_of(entry, "pubDate")
        else:
            title = _text_of(entry, f"{_ATOM}title")
            url = _atom_link(entry)
            body = _text_of(entry, f"{_ATOM}content", f"{_ATOM}summary")
            when = _text_of(entry, f"{_ATOM}published", f"{_ATOM}updated")
        title = plain_text(title)
        if not title or not _http(url):
            continue
        if prefix_title:
            title = f"{feed_title}: {title}"
        items.append(NewsItem(feed_title, url, title, _cut(plain_text(body), max_text_chars),
                              _timestamp(when)))
        if len(items) >= max_items:
            break
    return items


def _download(client: httpx.Client, url: str) -> bytes | None:
    """The body of a 200 answer, following up to three redirects over http(s),
    or None. A body over 2 MB is abandoned while it streams."""
    for _ in range(MAX_REDIRECTS + 1):
        if not _http(url):
            logger.warning("News feed refused: not an http link")
            return None
        with client.stream("GET", url, timeout=TIMEOUT_SECONDS, follow_redirects=False,
                           headers={"User-Agent": USER_AGENT}) as response:
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("location", "")
                url = urljoin(url, location) if location else ""
                continue
            if response.status_code != 200:
                logger.warning("News feed answered HTTP %s", response.status_code)
                return None
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > MAX_BODY_BYTES:
                    logger.warning("News feed body is over %d bytes", MAX_BODY_BYTES)
                    return None
            return bytes(body)
    logger.warning("News feed redirected more than %d times", MAX_REDIRECTS)
    return None


def fetch_feed(client: httpx.Client, url: str, *, max_items: int,
               max_text_chars: int) -> list[NewsItem]:
    """The feed's items, or [] on any failure (never raises)."""
    try:
        body = _download(client, url)
        if body is None:
            return []
        path = urlsplit(url).path
        items = parse_feed(body, urlsplit(url).hostname or "news", max_items=max_items,
                           max_text_chars=max_text_chars,
                           prefix_title=urlsplit(url).hostname == "github.com"
                           and path.endswith("/releases.atom"))
    except Exception as exc:  # a feed must never break the worker
        logger.warning("News feed failed: %s", type(exc).__name__)
        return []
    logger.info("News feed read: %d items", len(items))
    return items
