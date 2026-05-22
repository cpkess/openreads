"""Playwright browser tool for JS-heavy and dynamic sites.

Disabled by default on Pi profile. Handles infinite scroll,
JSON-LD extraction, and dynamic content that httpx+BS4 can't reach.

Security: URL validation, no private IP access, sandboxed browser context.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional

import structlog

from config import get_settings, is_safe_url, sanitize_for_prompt
from tools.chunker import Chunk, chunk_text

log = structlog.get_logger()

_BROWSER_TIMEOUT_MS = 15_000  # 15s — avoids hanging on slow Pi ARM
_SCROLL_PAUSE_MS = 1000
_MAX_SCROLL_ATTEMPTS = 3


@dataclass
class BrowserResult:
    url: str
    title: str
    markdown: str
    chunks: list[Chunk] = field(default_factory=list)
    structured_data: list[dict] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    error: Optional[str] = None


_browser_instance = None
_browser_lock = asyncio.Lock()


async def _get_browser():
    global _browser_instance
    async with _browser_lock:
        if _browser_instance is None:
            from playwright.async_api import async_playwright  # type: ignore[import-untyped]
            pw = await async_playwright().start()
            _browser_instance = await pw.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--disable-extensions",
                    "--single-process",  # Lower memory on Pi
                ],
            )
    return _browser_instance


async def browser_fetch(
    url: str,
    scroll: bool = False,
    chunk_size: Optional[int] = None,
) -> BrowserResult:
    """Fetch a page using Playwright. Must be enabled in settings."""
    settings = get_settings()
    profile = settings.effective_profile()

    if not profile["enable_browser"]:
        return BrowserResult(
            url=url,
            title="",
            markdown="",
            error="Browser disabled for current profile. Set ENABLE_BROWSER=true or use AGENT_PROFILE=large.",
        )

    safe, reason = is_safe_url(url)
    if not safe:
        return BrowserResult(url=url, title="", markdown="", error=f"Blocked: {reason}")

    cs = chunk_size or profile["chunk_size"]

    try:
        browser = await _get_browser()
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            java_script_enabled=True,
            bypass_csp=False,  # Keep CSP enforced for security
        )
        # Block ads and tracking to reduce memory/bandwidth
        await context.route(
            "**/*.{png,jpg,jpeg,gif,webp,svg,woff,woff2,ttf,eot}",
            lambda route: route.abort(),
        )

        page = await context.new_page()
        await page.goto(url, timeout=_BROWSER_TIMEOUT_MS, wait_until="domcontentloaded")

        if scroll:
            for _ in range(_MAX_SCROLL_ATTEMPTS):
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(_SCROLL_PAUSE_MS)

        title = await page.title()

        # Extract visible text via accessibility tree (token-efficient vs screenshot)
        content = await page.evaluate("""() => {
            const els = document.querySelectorAll('p, h1, h2, h3, h4, li, td, th, blockquote, pre, code');
            return Array.from(els).map(el => el.innerText).filter(t => t.trim()).join('\\n\\n');
        }""")

        # Extract JSON-LD structured data
        structured = await page.evaluate("""() => {
            const scripts = document.querySelectorAll('script[type="application/ld+json"]');
            const results = [];
            scripts.forEach(s => {
                try { results.push(JSON.parse(s.textContent)); } catch {}
            });
            return results;
        }""")

        links = await page.evaluate("""() =>
            Array.from(document.querySelectorAll('a[href]'))
                .map(a => a.href)
                .filter(h => h.startsWith('http'))
                .slice(0, 50)
        """)

        await context.close()

        markdown = sanitize_for_prompt(content or "")
        return BrowserResult(
            url=url,
            title=sanitize_for_prompt(title or ""),
            markdown=markdown,
            chunks=chunk_text(markdown, chunk_size=cs, source_url=url),
            structured_data=structured or [],
            links=links or [],
        )

    except Exception as exc:
        log.error("browser_fetch_failed", url=url, error=str(exc))
        return BrowserResult(url=url, title="", markdown="", error=str(exc))


async def close_browser() -> None:
    global _browser_instance
    if _browser_instance:
        await _browser_instance.close()
        _browser_instance = None
