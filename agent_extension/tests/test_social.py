"""Tests for social media tools — mocks network calls."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from tools.social import SocialPost, SocialResult, social_search, _hn_search


def test_social_post_dataclass():
    p = SocialPost(platform="hackernews", id="123", title="Title", body="text",
                   url="https://hn.com/123", author="user")
    assert p.score == 0
    assert p.comments == []


@pytest.mark.asyncio
async def test_hn_search_success():
    mock_data = {
        "hits": [
            {
                "objectID": "42",
                "title": "Test Story",
                "story_text": "Some text",
                "url": "https://example.com",
                "author": "user1",
                "points": 100,
                "num_comments": 20,
                "created_at_i": 1700000000,
            }
        ]
    }

    mock_resp = MagicMock()
    mock_resp.json.return_value = mock_data
    mock_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.get = AsyncMock(return_value=mock_resp)

    with patch("tools.social.httpx.AsyncClient", return_value=mock_client):
        result = await _hn_search("test query", limit=5)
        assert result.platform == "hackernews"
        assert len(result.posts) == 1
        assert result.posts[0].title == "Test Story"
        assert result.posts[0].score == 100


@pytest.mark.asyncio
async def test_reddit_missing_credentials():
    result = await social_search(query="test", platform="reddit")
    # Should return error about missing credentials, not crash
    assert result.error is not None
    assert "credential" in result.error.lower() or "not configured" in result.error.lower()


@pytest.mark.asyncio
async def test_social_search_dispatch():
    mock_result = SocialResult(platform="hackernews", query="test")

    with patch("tools.social._hn_search", return_value=mock_result) as mock_hn:
        result = await social_search(query="test", platform="hackernews")
        assert result.platform == "hackernews"
        mock_hn.assert_called_once_with("test", 10)


@pytest.mark.asyncio
async def test_social_search_limit_cap():
    """Limit is capped at 25 to prevent abuse."""
    mock_result = SocialResult(platform="hackernews", query="test")

    with patch("tools.social._hn_search", return_value=mock_result) as mock_hn:
        await social_search(query="test", platform="hackernews", limit=9999)
        called_limit = mock_hn.call_args[0][1]
        assert called_limit <= 25
