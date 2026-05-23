"""MCP (Model Context Protocol) server.

Exposes the same research tools as MCP resources so Claude Code,
Cursor, Continue.dev, and other MCP clients can use them.

Transport: stdio (default) — safe for local use.
Run: python mcp_server.py
"""
from __future__ import annotations

import asyncio
import json
import sys

import structlog

from config import get_settings, is_safe_url
from tools.scraper import scrape_url
from tools.search import web_search
from tools.social import social_search

log = structlog.get_logger()

try:
    from mcp.server import Server  # type: ignore[import-untyped]
    from mcp.server.stdio import stdio_server  # type: ignore[import-untyped]
    from mcp import types as mcp_types  # type: ignore[import-untyped]
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False

settings = get_settings()


def _build_server() -> "Server":
    server = Server("deep-research-agent")

    @server.list_tools()
    async def list_tools() -> list[mcp_types.Tool]:
        return [
            mcp_types.Tool(
                name="web_search",
                description="Search the web and return structured results for LLM consumption.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "max_results": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10},
                    },
                    "required": ["query"],
                },
            ),
            mcp_types.Tool(
                name="scrape_url",
                description="Fetch URL content and return clean markdown chunks.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "URL to scrape"},
                    },
                    "required": ["url"],
                },
            ),
            mcp_types.Tool(
                name="hackernews_search",
                description="Search Hacker News for discussions, posts, and technical content.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
                    },
                    "required": ["query"],
                },
            ),
            mcp_types.Tool(
                name="reddit_search",
                description="Search Reddit for community discussions. Requires Reddit API credentials.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "subreddit": {"type": "string", "description": "Specific subreddit (optional)"},
                        "limit": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
                    },
                    "required": ["query"],
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[mcp_types.TextContent]:
        try:
            if name == "web_search":
                result = await web_search(
                    query=arguments["query"],
                    max_results=arguments.get("max_results", 5),
                )
                text = "\n\n".join(
                    f"**{r.title}**\n{r.snippet}\nURL: {r.url}"
                    for r in result.results
                )
                if result.error:
                    text = f"Error: {result.error}"
                return [mcp_types.TextContent(type="text", text=text or "No results found.")]

            elif name == "scrape_url":
                url = arguments["url"]
                safe, reason = is_safe_url(url)
                if not safe:
                    return [mcp_types.TextContent(type="text", text=f"Blocked: {reason}")]
                result = await scrape_url(url)
                if result.error:
                    return [mcp_types.TextContent(type="text", text=f"Error: {result.error}")]
                # Return first 3 chunks
                text = "\n\n---\n\n".join(c.text for c in result.chunks[:3])
                return [mcp_types.TextContent(type="text", text=text or "No content extracted.")]

            elif name == "hackernews_search":
                result = await social_search(
                    query=arguments["query"],
                    platform="hackernews",
                    limit=arguments.get("limit", 5),
                )
                if result.error:
                    return [mcp_types.TextContent(type="text", text=f"Error: {result.error}")]
                text = "\n\n".join(
                    f"**{p.title}** (score: {p.score})\n{p.body}\nURL: {p.url}"
                    for p in result.posts
                )
                return [mcp_types.TextContent(type="text", text=text or "No posts found.")]

            elif name == "reddit_search":
                result = await social_search(
                    query=arguments["query"],
                    platform="reddit",
                    subreddit=arguments.get("subreddit"),
                    limit=arguments.get("limit", 5),
                )
                if result.error:
                    return [mcp_types.TextContent(type="text", text=f"Error: {result.error}")]
                text = "\n\n".join(
                    f"**{p.title}** (score: {p.score})\n{p.body}\nURL: {p.url}"
                    for p in result.posts
                )
                return [mcp_types.TextContent(type="text", text=text or "No posts found.")]

            else:
                return [mcp_types.TextContent(type="text", text=f"Unknown tool: {name}")]

        except Exception as exc:
            log.error("mcp_tool_error", tool=name, error=str(exc))
            return [mcp_types.TextContent(type="text", text=f"Tool error: {exc}")]

    return server


async def main():
    if not MCP_AVAILABLE:
        print("ERROR: mcp package not installed. Run: pip install mcp", file=sys.stderr)
        sys.exit(1)
    server = _build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
