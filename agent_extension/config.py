from __future__ import annotations

import secrets
from enum import Enum
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentProfile(str, Enum):
    PI = "pi"           # 2K context, no browser, aggressive chunking
    STANDARD = "standard"  # 8K context, browser optional
    LARGE = "large"     # 32K context, all features


PROFILE_DEFAULTS: dict[AgentProfile, dict] = {
    AgentProfile.PI: {
        "chunk_size": 800,
        "max_tokens_per_call": 2000,
        "max_steps": 4,
        "enable_browser": False,
        "search_max_results": 3,
    },
    AgentProfile.STANDARD: {
        "chunk_size": 1500,
        "max_tokens_per_call": 8000,
        "max_steps": 5,
        "enable_browser": False,
        "search_max_results": 5,
    },
    AgentProfile.LARGE: {
        "chunk_size": 4000,
        "max_tokens_per_call": 32000,
        "max_steps": 8,
        "enable_browser": True,
        "search_max_results": 10,
    },
}

# RFC-1918 and loopback prefixes to block in URL inputs (SSRF prevention)
BLOCKED_IP_PREFIXES = (
    "http://10.", "https://10.",
    "http://172.16.", "https://172.16.",
    "http://192.168.", "https://192.168.",
    "http://127.", "https://127.",
    "http://localhost", "https://localhost",
    "http://0.", "https://0.",
)
BLOCKED_SCHEMES = ("file://", "data://", "ftp://", "gopher://")

# Tokens that could break LLM prompt structure
PROMPT_INJECTION_TOKENS = ("<|", "[INST]", "[/INST]", "###", "<s>", "</s>", "<<SYS>>")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Search
    tavily_api_key: Optional[str] = None
    brave_api_key: Optional[str] = None

    # Reddit
    reddit_client_id: Optional[str] = None
    reddit_client_secret: Optional[str] = None
    reddit_user_agent: str = "DeepResearchAgent/1.0"

    # LLM
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "mistral:7b"
    llm_api_key: str = "ollama"

    # Server — default binds ONLY to loopback
    agent_host: str = "127.0.0.1"
    agent_port: int = 8000
    agent_api_key: Optional[str] = None  # Required if host != 127.0.0.1

    # Profile
    agent_profile: AgentProfile = AgentProfile.STANDARD

    # Feature flags (overridable per-request but bounded by profile)
    enable_browser: bool = False
    respect_robots_txt: bool = True

    @field_validator("agent_host")
    @classmethod
    def validate_host(cls, v: str, info) -> str:
        # Allow any host only if an API key is also configured
        # We validate the combination after full object init in get_settings()
        return v

    def effective_profile(self) -> dict:
        p = PROFILE_DEFAULTS[self.agent_profile].copy()
        # Per-env overrides for enable_browser (only allowed to disable, not enable on PI)
        if self.agent_profile == AgentProfile.PI:
            p["enable_browser"] = False  # never allow on PI profile
        else:
            p["enable_browser"] = self.enable_browser
        return p

    def is_network_exposed(self) -> bool:
        return self.agent_host not in ("127.0.0.1", "::1", "localhost")

    def validate_security(self) -> None:
        if self.is_network_exposed() and not self.agent_api_key:
            raise RuntimeError(
                "AGENT_HOST is set to a non-loopback address but AGENT_API_KEY is empty. "
                "Set a strong AGENT_API_KEY before exposing the agent to the network."
            )


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.validate_security()
    return _settings


def sanitize_for_prompt(text: str) -> str:
    for token in PROMPT_INJECTION_TOKENS:
        text = text.replace(token, "")
    return text


def is_safe_url(url: str) -> tuple[bool, str]:
    url_lower = url.lower().strip()
    for scheme in BLOCKED_SCHEMES:
        if url_lower.startswith(scheme):
            return False, f"Blocked scheme: {scheme}"
    for prefix in BLOCKED_IP_PREFIXES:
        if url_lower.startswith(prefix.lower()):
            return False, f"Blocked private/loopback address"
    return True, ""
