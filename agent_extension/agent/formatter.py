"""Output formatting for research results."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class Source:
    url: str
    title: str
    provider: str
    relevance: float = 1.0


@dataclass
class ResearchReport:
    query: str
    summary: str
    findings: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    steps_taken: int = 0
    profile_used: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [f"# Research Report\n\n**Query:** {self.query}\n"]
        if self.error:
            lines.append(f"> Error: {self.error}")
            return "\n".join(lines)

        lines.append(f"## Summary\n\n{self.summary}\n")

        if self.findings:
            lines.append("## Key Findings\n")
            for i, finding in enumerate(self.findings, 1):
                lines.append(f"{i}. {finding}")
            lines.append("")

        if self.sources:
            lines.append("## Sources\n")
            for s in self.sources:
                lines.append(f"- [{s.title or s.url}]({s.url}) *(via {s.provider})*")

        lines.append(f"\n---\n*Steps taken: {self.steps_taken} | Profile: {self.profile_used}*")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
