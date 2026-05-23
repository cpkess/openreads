"""Research planner — breaks a query into sub-tasks and selects tools.

Designed to work without tool calling (uses structured XML-style prompting
as a fallback for local LLMs that don't support JSON function calling).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import httpx
import structlog

from config import get_settings, sanitize_for_prompt

log = structlog.get_logger()

ToolName = Literal["search", "scrape", "social_hn", "social_reddit", "browser", "done"]


@dataclass
class ToolCall:
    tool: ToolName
    args: dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""


SYSTEM_PROMPT = """You are a research planning assistant. Given a research query, produce a JSON plan.

Respond ONLY with valid JSON matching this schema:
{
  "sub_questions": ["question 1", "question 2"],
  "steps": [
    {"tool": "search", "args": {"query": "..."}, "reasoning": "..."},
    {"tool": "scrape", "args": {"url": "..."}, "reasoning": "..."},
    {"tool": "social_hn", "args": {"query": "..."}, "reasoning": "..."},
    {"tool": "social_reddit", "args": {"query": "...", "subreddit": "optional"}, "reasoning": "..."}
  ]
}

Available tools: search (web search), scrape (fetch a URL), social_hn (Hacker News), social_reddit (Reddit).
Keep steps to 5 maximum. Use search first, then scrape specific promising URLs.
Respond with ONLY the JSON object, no other text."""


def _parse_plan_json(text: str) -> Optional[dict]:
    """Extract JSON from LLM response, handling markdown code fences."""
    text = text.strip()
    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in response
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


async def plan_research(query: str, max_steps: int = 5) -> list[ToolCall]:
    """Ask the local LLM to decompose a research query into tool calls."""
    settings = get_settings()
    user_msg = f"Research query: {sanitize_for_prompt(query)}"

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{settings.llm_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={
                    "model": settings.llm_model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 800,
                },
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        log.warning("planner_llm_failed", error=str(exc))
        # Fallback: simple search-only plan
        return [ToolCall(tool="search", args={"query": query}, reasoning="LLM unavailable — default to search")]

    plan = _parse_plan_json(content)
    if not plan:
        log.warning("planner_parse_failed", raw=content[:200])
        return [ToolCall(tool="search", args={"query": query}, reasoning="Could not parse LLM plan")]

    steps = plan.get("steps", [])[:max_steps]
    tool_calls: list[ToolCall] = []
    valid_tools: set[ToolName] = {"search", "scrape", "social_hn", "social_reddit", "browser", "done"}

    for step in steps:
        tool = step.get("tool", "")
        if tool not in valid_tools:
            continue
        tool_calls.append(ToolCall(
            tool=tool,  # type: ignore[arg-type]
            args=step.get("args", {}),
            reasoning=step.get("reasoning", ""),
        ))

    if not tool_calls:
        tool_calls = [ToolCall(tool="search", args={"query": query})]

    return tool_calls
