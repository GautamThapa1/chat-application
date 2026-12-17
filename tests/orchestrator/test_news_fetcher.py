"""The news feed fetcher: RSS and Atom, hostile input, no feed text in logs."""

import logging
from datetime import datetime, timezone

import httpx

from backend.orchestrator import news_fetcher
from backend.orchestrator.news_fetcher import fetch_feed, parse_feed

ATOM = b"""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Atom Blog</title>
 <entry><title>First post</title>
  <link rel="alternate" href="https://example.com/1"/>
  <updated>2026-12-10T08:30:00Z</updated>
  <content type="html">&lt;p&gt;Hello &lt;b&gt;world&lt;/b&gt; &amp;amp; more&lt;/p&gt;</content></entry>
</feed>"""

RSS = b"""<?xml version="1.0"?>
<rss version="2.0"><channel><title>RSS Blog</title>
 <item><title>Second post</title><link>https://example.com/2</link>
  <pubDate>Thu, 10 Dec 2026 08:30:00 +0000</pubDate>
  <description>&lt;p&gt;Plain &lt;i&gt;text&lt;/i&gt; here&lt;/p&gt;</description></item>
</channel></rss>"""

GITHUB = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Release notes from fastapi</title>
 <entry><title>0.168.1</title>
  <link rel="alternate" type="text/html" href="https://github.com/fastapi/fastapi/releases/tag/0.168.1"/>
  <updated>2026-12-09T10:00:00Z</updated>
  <content type="html">&lt;h2&gt;Fixes&lt;/h2&gt;
&lt;ul&gt;
&lt;li&gt;Fix &lt;code&gt;Depends&lt;/code&gt; caching. PR #1 by @someone.&lt;/li&gt;
&lt;/ul&gt;</content></entry>
</feed>"""


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def serve(body, status=200, headers=None):
    return client_for(lambda request: httpx.Response(status, content=body, headers=headers))


def fetch(client, url="https://example.com/feed.xml", **kwargs):
    kwargs.setdefault("max_items", 30)
    kwargs.setdefault("max_text_chars", 4000)
    return fetch_feed(client, url, **kwargs)


def test_parses_rss_and_atom():
    [atom] = fetch(serve(ATOM))
    assert (atom.source, atom.title, atom.url) == ("Atom Blog", "First post", "https://example.com/1")
    assert atom.text == "Hello world & more"
    assert atom.published_at == int(datetime(2026, 12, 10, 8, 30, tzinfo=timezone.utc).timestamp())
    [rss] = fetch(serve(RSS))
    assert (rss.source, rss.title, rss.url) == ("RSS Blog", "Second post", "https://example.com/2")
    assert rss.text == "Plain text here"
    assert rss.published_at == atom.published_at


def test_github_release_feed_title_has_feed_name_and_text_is_unescaped():
    [item] = fetch(serve(GITHUB), url="https://github.com/fastapi/fastapi/releases.atom")
    assert item.title == "Release notes from fastapi: 0.168.1"
    assert item.url.endswith("/releases/tag/0.168.1")
    assert "<" not in item.text and "&lt;" not in item.text
    assert "Fix Depends caching" in item.text


def test_drops_items_without_http_link_or_title():
    body = b"""<rss version="2.0"><channel><title>T</title>
      <item><title>js</title><link>javascript:alert(1)</link></item>
      <item><title>file</title><link>file:///etc/passwd</link></item>
      <item><title>nolink</title></item>
      <item><title>  </title><link>https://example.com/x</link></item>
      <item><title>ok</title><link>https://example.com/ok</link></item>
    </channel></rss>"""
    assert [i.title for i in fetch(serve(body))] == ["ok"]


def test_entity_expansion_is_refused():
    bomb = b"""<?xml version="1.0"?>
<!DOCTYPE lolz [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]>
<rss version="2.0"><channel><title>&b;</title>
<item><title>&b;</title><link>https://example.com/1</link></item></channel></rss>"""
    assert fetch(serve(bomb)) == []


def test_oversized_body_is_cut_off():
    def chunks():
        for _ in range(40):
            yield b"x" * 100_000  # 4 MB, never fully read
    client = client_for(lambda request: httpx.Response(200, content=chunks()))
    assert fetch(client) == []
    huge = RSS.replace(b"</channel>", b"<!--" + b"x" * 2_100_000 + b"--></channel>")
    assert fetch(serve(huge)) == []


def test_http_error_timeout_and_redirect_to_non_http_return_empty():
    assert fetch(serve(RSS, status=404)) == []
    assert fetch(serve(b"<html><body>hi</body></html>")) == []

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)
    assert fetch(client_for(slow)) == []

    to_file = serve(b"", status=302, headers={"location": "file:///etc/passwd"})
    assert fetch(to_file) == []
    loop = serve(b"", status=302, headers={"location": "https://example.com/feed.xml"})
    assert fetch(loop) == []
    assert fetch(serve(RSS), url="ftp://example.com/feed") == []


def test_redirects_are_followed_up_to_three():
    def handler(request):
        hop = int(request.url.path.removeprefix("/hop") or 0)
        if hop < 3:
            return httpx.Response(302, headers={"location": f"https://example.com/hop{hop + 1}"})
        return httpx.Response(200, content=RSS)
    assert len(fetch(client_for(handler), url="https://example.com/hop0")) == 1

    def four(request):
        hop = int(request.url.path.removeprefix("/hop") or 0)
        if hop < 4:
            return httpx.Response(302, headers={"location": f"https://example.com/hop{hop + 1}"})
        return httpx.Response(200, content=RSS)
    assert fetch(client_for(four), url="https://example.com/hop0") == []


def test_text_is_cut_to_limit_and_items_to_max():
    items = "".join(f"<item><title>t{i}</title><link>https://example.com/{i}</link>"
                    f"<description>{'word ' * 100}</description></item>" for i in range(5))
    body = f'<rss version="2.0"><channel><title>T</title>{items}</channel></rss>'.encode()
    result = fetch(serve(body), max_items=3, max_text_chars=50)
    assert [i.title for i in result] == ["t0", "t1", "t2"]
    assert all(len(i.text) <= 50 for i in result)
    assert parse_feed(body, "T", max_items=2, max_text_chars=10)[0].text == "word word"[:10]


def test_no_feed_text_in_logs(caplog):
    marker = "SECRET-MARKER-123"
    good = RSS.replace(b"Second post", marker.encode()).replace(b"Plain", marker.encode())
    bad = b"<rss><channel><title>" + marker.encode() + b"</title><item></channel>"
    with caplog.at_level(logging.DEBUG):
        assert len(fetch(serve(good))) == 1
        assert fetch(serve(bad)) == []
        assert fetch(serve(marker.encode(), status=500)) == []
    assert marker not in caplog.text
    assert caplog.records  # something was logged: counts and error names
    assert news_fetcher.logger.name == "backend.orchestrator.news_fetcher"
