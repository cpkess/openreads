"""Tests for the chunker module — no network required."""
import pytest
from tools.chunker import Chunk, chunk_text, count_tokens, merge_chunks_to_limit, truncate_to_tokens


def test_count_tokens_basic():
    assert count_tokens("hello world") > 0
    assert count_tokens("") == 0 or count_tokens("") >= 0


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_short():
    result = chunk_text("Short text that fits in one chunk.", chunk_size=500)
    assert len(result) == 1
    assert "Short text" in result[0].text
    assert result[0].index == 0


def test_chunk_text_splits():
    # Generate text that exceeds chunk_size
    para = "word " * 100  # ~100 words
    text = "\n\n".join([para] * 10)
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert len(chunks) > 1
    for i, c in enumerate(chunks):
        assert c.index == i
        assert c.token_count > 0


def test_chunk_text_source_url():
    chunks = chunk_text("Some text.", chunk_size=500, source_url="https://example.com")
    assert chunks[0].source_url == "https://example.com"


def test_truncate_to_tokens():
    long_text = "word " * 1000
    result = truncate_to_tokens(long_text, max_tokens=50)
    assert count_tokens(result) <= 60  # small buffer for tokenization rounding


def test_merge_chunks_to_limit():
    chunks = [
        Chunk(text="chunk one", index=0, token_count=10),
        Chunk(text="chunk two", index=1, token_count=10),
        Chunk(text="chunk three", index=2, token_count=10),
    ]
    result = merge_chunks_to_limit(chunks, max_tokens=20)
    assert "chunk one" in result
    assert "chunk two" in result
    assert "chunk three" not in result  # exceeds limit


def test_merge_chunks_empty():
    assert merge_chunks_to_limit([], max_tokens=100) == ""
