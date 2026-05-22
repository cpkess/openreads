"""Research orchestrator — executes the research plan and synthesizes results.

Implements a single-pass pipeline (not a loop) to avoid runaway behavior
on slow Pi hardware. Max steps and timeouts are hard-capped.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx
import structlog

from agent.formatter import ResearchReport, Source
from agent.planner import ToolCall, plan_research
from config import get_settings, sanitize_for_prompt
from tools.browser import browser_fetch
from tools.chunker import merge_chunks_to_limit
from tools.scraper import scrape_url
from tools.search import SearchResult, web_search
from tools.social import social_search

log = structlog.get_logger()

STEP_TIMEOUT = 30  # seconds per tool call

SYNTHESIS_PROMPT = """You are a research analyst. Synthesize the following research findings into a clear report.

Query: {query}

Findings:
{findings}

Respond with JSON:
{{
  "summary": "2-4 sentence executive summary",
  "key_findings": ["finding 1", "finding 2", "finding 3"]
}}

Respond with ONLY the JSON object."""


@dataclass
class OrchestratorResult:
    report: ResearchReport
    raw_findings: list[str] = field(default_factory=list)


async def _execute_tool(call: ToolCall, profile: dict) -> tuple[str, list[Source]]:
    """Run one tool call and return (text_content, sources)."""
    sources: list[Source] = []
    content_parts: list[str] = []

    if call.tool == "search":
        query = call.args.get("query", "")
        result = await web_search(query, include_full_content=False)
        for r in result.results:
            sources.append(Source(url=r.url, title=r.title, provider=result.provider))
            content_parts.append(f"**{r.title}**\n{r.snippet}\nURL: {r.url}")
        return "\n\n".join(content_parts), sources

    elif call.tool == "scrape":
        url = call.args.get("url", "")
        if not url:
            return "", []
        result = await scrape_url(url)
        if result.error:
            return f"Scrape failed: {result.error}", []
        sources.append(Source(url=result.url, title=result.title, provider=result.provider))
        text = merge_chunks_to_limit(result.chunks, profile["max_tokens_per_call"] // 2)
        return text, sources

    elif call.tool == "browser":
        url = call.args.get("url", "")
        if not url:
            return "", []
        result = await browser_fetch(url, scroll=call.args.get("scroll", False))
        if result.error:
            return f"Browser failed: {result.error}", []
        sources.append(Source(url=result.url, title=result.title, provider="playwright"))
        text = merge_chunks_to_limit(result.chunks, profile["max_tokens_per_call"] // 2)
        return text, sources

    elif call.tool in ("social_hn", "social_reddit"):
        platform = "hackernews" if call.tool == "social_hn" else "reddit"
        result = await social_search(
            query=call.args.get("query", ""),
            platform=platform,  # type: ignore[arg-type]
            subreddit=call.args.get("subreddit"),
            limit=min(call.args.get("limit", 5), 10),
        )
        if result.error:
            return f"Social search failed: {result.error}", []
        for post in result.posts:
            sources.append(Source(url=post.url, title=post.title, provider=platform))
            snippet = f"**{post.title}** (score: {post.score})\n{post.body[:500]}"
            content_parts.append(snippet)
        return "\n\n".join(content_parts), sources

    return "", []


async def _synthesize(query: str, findings: list[str], settings) -> tuple[str, list[str]]:
    """Ask the local LLM to synthesize findings into a summary."""
    import json, re

    max_finding_tokens = 3000
    combined = "\n\n---\n\n".join(findings)
    # Rough truncation
    if len(combined) > max_finding_tokens * 4:
        combined = combined[: max_finding_tokens * 4]

    prompt = SYNTHESIS_PROMPT.format(
        query=sanitize_for_prompt(query),
        findings=combined,
    )

    try:
        async with httpx.AsyncClient(timeout=45) as client:
            resp = await client.post(
                f"{settings.llm_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={
                    "model": settings.llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 600,
                },
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()

        # Strip markdown fences
        content = re.sub(r"^```(?:json)?\n?", "", content)
        content = re.sub(r"\n?```$", "", content)
        parsed = json.loads(content)
        return parsed.get("summary", ""), parsed.get("key_findings", [])
    except Exception as exc:
        log.warning("synthesis_failed", error=str(exc))
        # Fallback: return first finding as summary
        summary = findings[0][:500] if findings else "No findings."
        return summary, []


async def run_research(query: str) -> ResearchReport:
    """Full research pipeline: plan → execute → synthesize → report."""
    settings = get_settings()
    profile = settings.effective_profile()
    start = time.time()

    log.info("research_start", query=query, profile=settings.agent_profile)

    # Step 1: Plan
    plan = await plan_research(query, max_steps=profile["max_steps"])
    log.info("plan_created", steps=len(plan))

    # Step 2: Execute each tool call with timeout
    all_findings: list[str] = []
    all_sources: list[Source] = []
    steps_taken = 0

    for call in plan:
        if call.tool == "done":
            break
        log.info("executing_step", tool=call.tool, args=call.args)
        try:
            content, sources = await asyncio.wait_for(
                _execute_tool(call, profile),
                timeout=STEP_TIMEOUT,
            )
            if content:
                all_findings.append(content)
                all_sources.extend(sources)
        except asyncio.TimeoutError:
            log.warning("step_timeout", tool=call.tool)
        except Exception as exc:
            log.error("step_error", tool=call.tool, error=str(exc))
        steps_taken += 1

    if not all_findings:
        return ResearchReport(
            query=query,
            summary="No findings were retrieved.",
            steps_taken=steps_taken,
            profile_used=settings.agent_profile.value,
            error="All tool calls returned empty results.",
        )

    # Step 3: Synthesize
    summary, key_findings = await _synthesize(query, all_findings, settings)

    # Deduplicate sources by URL
    seen_urls: set[str] = set()
    unique_sources: list[Source] = []
    for s in all_sources:
        if s.url not in seen_urls:
            seen_urls.add(s.url)
            unique_sources.append(s)

    elapsed = round(time.time() - start, 1)
    log.info("research_complete", elapsed_s=elapsed, sources=len(unique_sources))

    return ResearchReport(
        query=query,
        summary=summary or all_findings[0][:300],
        findings=key_findings,
        sources=unique_sources[:20],
        steps_taken=steps_taken,
        profile_used=settings.agent_profile.value,
    )
