"""Deep Research Agent — FastAPI server.

Exposes research tools via an OpenAI-compatible API so any local LLM
with function-calling support can use them directly.

Security defaults:
- Binds to 127.0.0.1 only unless AGENT_API_KEY is set
- API key required for any network-exposed binding
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

import structlog
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from agent.orchestrator import run_research
from config import get_settings
from tools.browser import close_browser
from tools.scraper import scrape_url
from tools.search import web_search
from tools.social import social_search

structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
)
log = structlog.get_logger()

_settings = get_settings()
_bearer = HTTPBearer(auto_error=False)


def _check_api_key(credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer)) -> None:
    if not _settings.is_network_exposed():
        return  # No auth needed for loopback-only
    expected = _settings.agent_api_key
    if not expected:
        return
    token = credentials.credentials if credentials else None
    if token != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(
        "server_start",
        host=_settings.agent_host,
        port=_settings.agent_port,
        profile=_settings.agent_profile,
        browser_enabled=_settings.effective_profile()["enable_browser"],
    )
    yield
    await close_browser()
    log.info("server_stop")


app = FastAPI(
    title="Deep Research Agent",
    description="LLM-optimized web research API for local models",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: only allow localhost origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://127.0.0.1", "http://localhost:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


# ── Request/Response Models ───────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    format: Literal["json", "markdown"] = "json"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=20)
    include_full_content: bool = False


class ScrapeRequest(BaseModel):
    url: str = Field(..., max_length=2000)
    max_chunks: int = Field(default=5, ge=1, le=20)


class SocialRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    platform: Literal["reddit", "hackernews", "youtube"] = "hackernews"
    subreddit: Optional[str] = Field(default=None, max_length=50)
    limit: int = Field(default=5, ge=1, le=25)
    include_comments: bool = False


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/v1/health")
async def health():
    p = _settings.effective_profile()
    return {
        "status": "ok",
        "profile": _settings.agent_profile.value,
        "browser_enabled": p["enable_browser"],
        "llm_model": _settings.llm_model,
        "llm_base_url": _settings.llm_base_url,
    }


@app.get("/v1/models")
async def list_models(_: None = Depends(_check_api_key)):
    return {
        "object": "list",
        "data": [{"id": "deep-research-agent", "object": "model"}],
    }


@app.post("/v1/research")
async def research(req: ResearchRequest, _: None = Depends(_check_api_key)):
    """Run a full research pipeline: plan → search/scrape/social → synthesize."""
    report = await run_research(req.query)
    if req.format == "markdown":
        return {"content": report.to_markdown(), "format": "markdown"}
    return report.to_dict()


@app.post("/v1/tools/search")
async def search(req: SearchRequest, _: None = Depends(_check_api_key)):
    """Raw web search. Returns structured results ready for LLM consumption."""
    result = await web_search(
        query=req.query,
        max_results=req.max_results,
        include_full_content=req.include_full_content,
    )
    return {
        "query": result.query,
        "provider": result.provider,
        "results": [
            {
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
                "full_content": r.full_content,
                "score": r.score,
                "published_date": r.published_date,
            }
            for r in result.results
        ],
        "error": result.error,
    }


@app.post("/v1/tools/scrape")
async def scrape(req: ScrapeRequest, _: None = Depends(_check_api_key)):
    """Scrape a URL and return LLM-ready markdown chunks."""
    result = await scrape_url(req.url)
    return {
        "url": result.url,
        "title": result.title,
        "provider": result.provider,
        "chunks": [
            {"index": c.index, "text": c.text, "token_count": c.token_count}
            for c in result.chunks[: req.max_chunks]
        ],
        "links": result.links[:20],
        "error": result.error,
    }


@app.post("/v1/tools/social")
async def social(req: SocialRequest, _: None = Depends(_check_api_key)):
    """Search social media platforms."""
    result = await social_search(
        query=req.query,
        platform=req.platform,
        subreddit=req.subreddit,
        limit=req.limit,
        include_comments=req.include_comments,
    )
    return {
        "platform": result.platform,
        "query": result.query,
        "posts": [
            {
                "id": p.id,
                "title": p.title,
                "body": p.body,
                "url": p.url,
                "author": p.author,
                "score": p.score,
                "comment_count": p.comment_count,
                "comments": p.comments,
            }
            for p in result.posts
        ],
        "error": result.error,
    }


# ── OpenAI-compatible tool definitions (for function calling) ─────────────────

@app.get("/v1/tools")
async def list_tools(_: None = Depends(_check_api_key)):
    """Return tool schemas in OpenAI function-calling format."""
    return {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for information. Returns titles, URLs, and snippets.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query"},
                            "max_results": {"type": "integer", "default": 5},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "scrape_url",
                    "description": "Fetch the content of a URL and return clean markdown text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "URL to fetch"},
                        },
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "social_search",
                    "description": "Search Hacker News or Reddit for posts and discussions.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "platform": {"type": "string", "enum": ["hackernews", "reddit"]},
                            "subreddit": {"type": "string", "description": "Reddit subreddit (optional)"},
                        },
                        "required": ["query", "platform"],
                    },
                },
            },
        ]
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=_settings.agent_host,
        port=_settings.agent_port,
        reload=False,
        log_level="info",
    )
