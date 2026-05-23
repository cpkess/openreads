"""Web search tool.

Primary: Tavily (best structured results for LLMs)
Fallback: DuckDuckGo (no API key required)
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config import get_settings, sanitize_for_prompt


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    full_content: Optional[str] = None
    score: float = 0.0
    published_date: Optional[str] = None


@dataclass
class SearchResponse:
    query: str
    results: list[SearchResult] = field(default_factory=list)
    provider: str = ""
    error: Optional[str] = None


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def _tavily_search(
    query: str,
    max_results: int,
    include_full_content: bool,
    api_key: str,
) -> SearchResponse:
    payload = {
        "query": query,
        "max_results": max_results,
        "include_raw_content": include_full_content,
        "include_answer": False,
        "search_depth": "basic",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        resp.raise_for_status()
        data = resp.json()

    results = []
    for r in data.get("results", []):
        results.append(SearchResult(
            title=sanitize_for_prompt(r.get("title", "")),
            url=r.get("url", ""),
            snippet=sanitize_for_prompt(r.get("content", "")),
            full_content=sanitize_for_prompt(r.get("raw_content") or "") or None,
            score=r.get("score", 0.0),
            published_date=r.get("published_date"),
        ))
    return SearchResponse(query=query, results=results, provider="tavily")


async def _ddg_search(query: str, max_results: int) -> SearchResponse:
    """DuckDuckGo fallback — no API key required."""
    try:
        from duckduckgo_search import DDGS  # type: ignore[import-untyped]
    except ImportError:
        return SearchResponse(query=query, error="duckduckgo-search not installed", provider="ddg")

    loop = asyncio.get_event_loop()

    def _sync_search():
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))

    raw = await loop.run_in_executor(None, _sync_search)
    results = [
        SearchResult(
            title=sanitize_for_prompt(r.get("title", "")),
            url=r.get("href", ""),
            snippet=sanitize_for_prompt(r.get("body", "")),
        )
        for r in raw
    ]
    return SearchResponse(query=query, results=results, provider="duckduckgo")


async def web_search(
    query: str,
    max_results: Optional[int] = None,
    include_full_content: bool = False,
) -> SearchResponse:
    """Search the web. Uses Tavily if API key is set, otherwise DuckDuckGo."""
    settings = get_settings()
    profile = settings.effective_profile()
    max_results = max_results or profile["search_max_results"]

    if settings.tavily_api_key:
        try:
            return await _tavily_search(
                query=query,
                max_results=max_results,
                include_full_content=include_full_content,
                api_key=settings.tavily_api_key,
            )
        except Exception as exc:
            # Fall through to DDG on Tavily failure
            import structlog
            structlog.get_logger().warning("tavily_failed", error=str(exc), query=query)

    return await _ddg_search(query, max_results)
