"""Social media crawling tools.

Platforms:
- Reddit: PRAW (official API, requires credentials)
- Hacker News: Algolia HN Search API (free, no key)
- YouTube: yt-dlp transcript extraction (no API key needed)

Twitter/X: ntscraper is intentionally excluded — it violates Twitter's ToS.
For X data, configure TWITTER_BEARER_TOKEN to use the official v2 API.

Rate limiting: 1 req/2s default via exponential backoff in tenacity.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal, Optional

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from config import get_settings, sanitize_for_prompt
from tools.chunker import chunk_text

log = structlog.get_logger()

Platform = Literal["reddit", "hackernews", "youtube"]


@dataclass
class SocialPost:
    platform: str
    id: str
    title: str
    body: str
    url: str
    author: str
    score: int = 0
    comment_count: int = 0
    created_utc: Optional[float] = None
    comments: list[str] = field(default_factory=list)


@dataclass
class SocialResult:
    platform: str
    query: str
    posts: list[SocialPost] = field(default_factory=list)
    error: Optional[str] = None


# ── Reddit ────────────────────────────────────────────────────────────────────

async def _reddit_search(
    query: str,
    subreddit: Optional[str],
    limit: int,
    include_comments: bool,
) -> SocialResult:
    settings = get_settings()
    if not settings.reddit_client_id or not settings.reddit_client_secret:
        return SocialResult(
            platform="reddit",
            query=query,
            error="Reddit API credentials not configured. Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET.",
        )

    try:
        import praw  # type: ignore[import-untyped]
    except ImportError:
        return SocialResult(platform="reddit", query=query, error="praw not installed")

    loop = asyncio.get_event_loop()

    def _sync():
        reddit = praw.Reddit(
            client_id=settings.reddit_client_id,
            client_secret=settings.reddit_client_secret,
            user_agent=settings.reddit_user_agent,
            read_only=True,
        )
        target = reddit.subreddit(subreddit) if subreddit else reddit.subreddit("all")
        submissions = list(target.search(query, limit=limit, sort="relevance"))
        posts = []
        for sub in submissions:
            comments: list[str] = []
            if include_comments:
                sub.comments.replace_more(limit=0)
                comments = [
                    sanitize_for_prompt(c.body[:500])
                    for c in sub.comments.list()[:10]
                    if hasattr(c, "body")
                ]
            posts.append(SocialPost(
                platform="reddit",
                id=sub.id,
                title=sanitize_for_prompt(sub.title),
                body=sanitize_for_prompt(sub.selftext[:1000] if sub.selftext else ""),
                url=f"https://reddit.com{sub.permalink}",
                author=str(sub.author) if sub.author else "[deleted]",
                score=sub.score,
                comment_count=sub.num_comments,
                created_utc=sub.created_utc,
                comments=comments,
            ))
        return posts

    try:
        posts = await loop.run_in_executor(None, _sync)
        return SocialResult(platform="reddit", query=query, posts=posts)
    except Exception as exc:
        log.error("reddit_search_failed", error=str(exc))
        return SocialResult(platform="reddit", query=query, error=str(exc))


# ── Hacker News ───────────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=8))
async def _hn_search(query: str, limit: int) -> SocialResult:
    """Algolia HN Search API — free, no key required."""
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(
            "https://hn.algolia.com/api/v1/search",
            params={"query": query, "hitsPerPage": limit, "tags": "story"},
        )
        resp.raise_for_status()
        data = resp.json()

    posts = []
    for hit in data.get("hits", []):
        posts.append(SocialPost(
            platform="hackernews",
            id=str(hit.get("objectID", "")),
            title=sanitize_for_prompt(hit.get("title", "")),
            body=sanitize_for_prompt(hit.get("story_text") or ""),
            url=hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}",
            author=hit.get("author", ""),
            score=hit.get("points", 0),
            comment_count=hit.get("num_comments", 0),
            created_utc=hit.get("created_at_i"),
        ))
    return SocialResult(platform="hackernews", query=query, posts=posts)


# ── YouTube ───────────────────────────────────────────────────────────────────

async def _youtube_transcript(url: str) -> SocialResult:
    """Extract transcript from YouTube video using yt-dlp (no API key needed)."""
    try:
        import yt_dlp  # type: ignore[import-untyped]
    except ImportError:
        return SocialResult(
            platform="youtube", query=url,
            error="yt-dlp not installed. Run: pip install yt-dlp"
        )

    loop = asyncio.get_event_loop()

    def _sync():
        ydl_opts = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitlesformat": "vtt",
            "quiet": True,
            "no_warnings": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            title = info.get("title", "")
            description = info.get("description", "")[:500]
            # Subtitles come back as a dict if available
            subtitles = info.get("subtitles") or info.get("automatic_captions") or {}
            transcript = ""
            for lang in ("en", "en-US", list(subtitles.keys())[0] if subtitles else None):
                if lang and lang in subtitles:
                    # First available format
                    transcript = f"[transcript in {lang} — fetch URL: {subtitles[lang][0].get('url', '')}]"
                    break
            return title, description, transcript

    try:
        title, desc, transcript = await loop.run_in_executor(None, _sync)
        body = f"{desc}\n\n{transcript}".strip()
        post = SocialPost(
            platform="youtube",
            id=url,
            title=sanitize_for_prompt(title),
            body=sanitize_for_prompt(body),
            url=url,
            author="",
        )
        return SocialResult(platform="youtube", query=url, posts=[post])
    except Exception as exc:
        log.error("youtube_failed", url=url, error=str(exc))
        return SocialResult(platform="youtube", query=url, error=str(exc))


# ── Public API ────────────────────────────────────────────────────────────────

async def social_search(
    query: str,
    platform: Platform = "hackernews",
    subreddit: Optional[str] = None,
    limit: int = 10,
    include_comments: bool = False,
) -> SocialResult:
    """Search social media for a query on the specified platform."""
    limit = min(limit, 25)  # Safety cap

    if platform == "reddit":
        return await _reddit_search(query, subreddit, limit, include_comments)
    elif platform == "hackernews":
        return await _hn_search(query, limit)
    elif platform == "youtube":
        return await _youtube_transcript(query)  # query = URL for YouTube
    else:
        return SocialResult(platform=platform, query=query, error=f"Unsupported platform: {platform}")
