"""HTTP API for the sidebar's News tab: the stored news articles, read-only.

The articles are public and shared by all users (they have no owner), so a
signed-in user only ever reads them. The tab is on while NEWS_FEEDS is set; the
route says so itself, and never sends the feed address (only what it covers)."""

from fastapi import APIRouter, Query, Request

from backend.generated import records_pb2
from backend.llm.graph import supervisor
from backend.orchestrator import records

router = APIRouter(prefix="/api", tags=["news"])


@router.get("/news")
async def list_news(request: Request, limit: int = Query(20, ge=1, le=100),
                    offset: int = Query(0, ge=0),
                    source: str = Query("", max_length=200)):
    """{"enabled": false} while news is switched off, so the sidebar hides the tab."""
    who = await records.identity(request)
    if not supervisor.news_enabled():
        return {"enabled": False, "feed": "", "feeds": [], "articles": [], "sources": [],
                "total": 0, "indexed": 0, "last_run": ""}
    found = await records.call(request, "ListNews",
                               records_pb2.NewsRequest(limit=limit, offset=offset,
                                                       source=source), who)
    return {
        "enabled": True, "feed": supervisor.news_subject(),
        "feeds": supervisor.news_subjects(),
        "sources": [{"name": s.name, "count": s.count} for s in found.sources],
        "articles": [{"id": a.id, "source": a.source, "title": a.title, "url": a.url, "text": a.text,
                      "published_at": a.published_at, "has_vector": a.has_vector}
                     for a in found.articles],
        "total": found.total, "indexed": found.indexed, "last_run": found.last_run_day,
    }
