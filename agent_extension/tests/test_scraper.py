"""Tests for scraper tool — mocks network calls."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from config import is_safe_url
from tools.scraper import ScrapeResult, scrape_url


def test_is_safe_url_blocks_private():
    safe, reason = is_safe_url("http://192.168.1.1/admin")
    assert not safe
    assert "private" in reason.lower() or "blocked" in reason.lower()

    safe, reason = is_safe_url("http://10.0.0.1")
    assert not safe

    safe, reason = is_safe_url("http://127.0.0.1:8080")
    assert not safe


def test_is_safe_url_blocks_file_scheme():
    safe, reason = is_safe_url("file:///etc/passwd")
    assert not safe


def test_is_safe_url_allows_public():
    safe, reason = is_safe_url("https://example.com/page")
    assert safe


def test_scrape_result_dataclass():
    r = ScrapeResult(url="https://example.com", title="Title", markdown="text")
    assert r.chunks == []
    assert r.error is None


@pytest.mark.asyncio
async def test_scrape_url_blocks_private_ip():
    result = await scrape_url("http://192.168.1.1/secret")
    assert result.error is not None
    assert "blocked" in result.error.lower()


@pytest.mark.asyncio
async def test_scrape_url_falls_back_to_bs4():
    """When crawl4ai unavailable, falls back to httpx+BS4."""
    import httpx

    html = b"<html><head><title>Test Page</title></head><body><main><p>Hello world</p></main></body></html>"

    mock_response = MagicMock()
    mock_response.text = html.decode()
    mock_response.headers = {"content-type": "text/html"}
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch("tools.scraper._scrape_crawl4ai", side_effect=RuntimeError("crawl4ai not installed")):
        with patch("tools.scraper.httpx.AsyncClient", return_value=mock_client):
            with patch("tools.scraper._check_robots", return_value=True):
                result = await scrape_url("https://example.com")
                assert result.provider == "httpx+bs4"
                assert "Hello world" in result.markdown
                assert result.title == "Test Page"
                assert len(result.chunks) >= 1
