"""Web scraping tool.

Primary: Crawl4AI (LLM-optimized markdown output, async)
Fallback: httpx + BeautifulSoup (lightweight, Pi-friendly)

Security: validates URLs before fetching to prevent SSRF.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional
from urllib.robotparser import RobotFileParser
from urllib.parse import urlparse

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from config import get_settings, is_safe_url, sanitize_for_prompt
from tools.chunker import Chunk, chunk_text

log = structlog.get_logger()

_SCRAPE_HEADERS = {
    "User-Agent": (
        "DeepResearchAgent/1.0 (+https://github.com/cpkess/openreads; "
        "research bot; contact: research@example.com)"
    ),
}


@dataclass
class ScrapeResult:
    url: str
    title: str
    markdown: str
    chunks: list[Chunk] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    error: Optional[str] = None
    provider: str = ""


def _check_robots(url: str) -> bool:
    """Return True if crawling is allowed by robots.txt."""
    settings = get_settings()
    if not settings.respect_robots_txt:
        return True
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()
        return rp.can_fetch(_SCRAPE_HEADERS["User-Agent"], url)
    except Exception:
        return True  # Assume allowed if robots.txt unreachable


async def _scrape_crawl4ai(url: str, chunk_size: int) -> ScrapeResult:
    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig  # type: ignore[import-untyped]
    except ImportError:
        raise RuntimeError("crawl4ai not installed")

    config = CrawlerRunConfig(
        word_count_threshold=10,
        excluded_tags=["nav", "footer", "header", "aside"],
        remove_overlay_elements=True,
        process_iframes=False,
    )
    browser_cfg = BrowserConfig(headless=True, verbose=False)

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        result = await crawler.arun(url=url, config=config)

    if not result.success:
        raise RuntimeError(result.error_message or "crawl4ai failed")

    markdown = sanitize_for_prompt(result.markdown or "")
    title = sanitize_for_prompt(result.metadata.get("title", "") if result.metadata else "")
    links = [l["href"] for l in (result.links.get("internal", []) + result.links.get("external", []))
             if isinstance(l, dict) and l.get("href", "").startswith("http")][:50]

    return ScrapeResult(
        url=url,
        title=title,
        markdown=markdown,
        chunks=chunk_text(markdown, chunk_size=chunk_size, source_url=url),
        links=links,
        provider="crawl4ai",
    )


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=5))
async def _scrape_httpx_bs4(url: str, chunk_size: int) -> ScrapeResult:
    try:
        from bs4 import BeautifulSoup  # type: ignore[import-untyped]
    except ImportError:
        raise RuntimeError("beautifulsoup4 not installed")

    async with httpx.AsyncClient(
        headers=_SCRAPE_HEADERS,
        timeout=20,
        follow_redirects=True,
        max_redirects=5,
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            raise RuntimeError(f"Non-HTML content-type: {content_type}")

    soup = BeautifulSoup(resp.text, "lxml")

    # Remove noise elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    title = soup.title.string if soup.title else ""
    # Extract main content heuristic
    main = soup.find("main") or soup.find("article") or soup.find("body")
    raw_text = main.get_text(separator="\n", strip=True) if main else ""
    markdown = sanitize_for_prompt(raw_text)

    links = [
        a["href"] for a in soup.find_all("a", href=True)
        if str(a["href"]).startswith("http")
    ][:50]

    return ScrapeResult(
        url=url,
        title=sanitize_for_prompt(title or ""),
        markdown=markdown,
        chunks=chunk_text(markdown, chunk_size=chunk_size, source_url=url),
        links=links,
        provider="httpx+bs4",
    )


async def scrape_url(url: str, chunk_size: Optional[int] = None) -> ScrapeResult:
    """Scrape a URL and return LLM-ready markdown chunks.

    Validates the URL for SSRF safety and robots.txt compliance before fetching.
    """
    safe, reason = is_safe_url(url)
    if not safe:
        return ScrapeResult(url=url, title="", markdown="", error=f"Blocked: {reason}")

    if not _check_robots(url):
        return ScrapeResult(url=url, title="", markdown="", error="Blocked by robots.txt")

    settings = get_settings()
    profile = settings.effective_profile()
    cs = chunk_size or profile["chunk_size"]

    # Try crawl4ai first, fall back to httpx+BS4
    try:
        return await _scrape_crawl4ai(url, cs)
    except Exception as e:
        log.warning("crawl4ai_failed", url=url, error=str(e))

    try:
        return await _scrape_httpx_bs4(url, cs)
    except Exception as e:
        log.error("scrape_failed", url=url, error=str(e))
        return ScrapeResult(url=url, title="", markdown="", error=str(e))


async def crawl_site(
    start_url: str,
    max_pages: int = 5,
    chunk_size: Optional[int] = None,
) -> list[ScrapeResult]:
    """Breadth-first crawl starting from start_url, up to max_pages."""
    visited: set[str] = set()
    queue = [start_url]
    results: list[ScrapeResult] = []

    settings = get_settings()
    # Rate limit: 1 req per 2s per domain by default
    rate_delay = 2.0

    while queue and len(visited) < max_pages:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)

        result = await scrape_url(url, chunk_size=chunk_size)
        results.append(result)

        if result.links:
            start_domain = urlparse(start_url).netloc
            same_domain = [
                l for l in result.links
                if urlparse(l).netloc == start_domain and l not in visited
            ]
            queue.extend(same_domain[:3])

        await asyncio.sleep(rate_delay)

    return results
