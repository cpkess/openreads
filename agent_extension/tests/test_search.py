"""Tests for search tool — uses DuckDuckGo (no API key needed for CI)."""
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from tools.search import SearchResponse, SearchResult, web_search, _ddg_search


def test_search_result_dataclass():
    r = SearchResult(title="Test", url="https://example.com", snippet="A snippet")
    assert r.title == "Test"
    assert r.score == 0.0
    assert r.full_content is None


def test_search_response_dataclass():
    resp = SearchResponse(query="test")
    assert resp.results == []
    assert resp.provider == ""


@pytest.mark.asyncio
async def test_ddg_fallback_no_key():
    """Test that DDG fallback returns correctly structured results."""
    mock_results = [
        {"title": "Result 1", "href": "https://example.com/1", "body": "Snippet 1"},
        {"title": "Result 2", "href": "https://example.com/2", "body": "Snippet 2"},
    ]

    class MockDDGS:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def text(self, query, max_results): return mock_results

    # Patch duckduckgo_search module that is imported inside _ddg_search
    import sys
    fake_ddg_module = MagicMock()
    fake_ddg_module.DDGS = MockDDGS
    with patch.dict(sys.modules, {"duckduckgo_search": fake_ddg_module}):
        result = await _ddg_search("test query", max_results=2)
        assert result.provider == "duckduckgo"
        assert len(result.results) == 2
        assert result.results[0].title == "Result 1"


@pytest.mark.asyncio
async def test_web_search_uses_ddg_without_tavily(monkeypatch):
    """web_search falls back to DDG when no Tavily key is set."""
    from config import Settings

    mock_resp = SearchResponse(
        query="test", results=[SearchResult(title="T", url="http://a.com", snippet="s")],
        provider="duckduckgo"
    )
    with patch("tools.search._ddg_search", return_value=mock_resp) as mock_ddg:
        with patch("tools.search.get_settings") as mock_settings:
            s = MagicMock()
            s.tavily_api_key = None
            s.effective_profile.return_value = {"search_max_results": 5}
            mock_settings.return_value = s
            result = await web_search("test query")
            assert result.provider == "duckduckgo"
            mock_ddg.assert_called_once()
