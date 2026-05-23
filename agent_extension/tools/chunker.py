"""Text chunking and token counting utilities.

Designed for small local LLMs with limited context windows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

def _make_token_counter():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(enc.encode(text))
    except Exception:
        # Fallback: ~4 chars per token (GPT approximation)
        return lambda text: len(text) // 4


count_tokens = _make_token_counter()


@dataclass
class Chunk:
    text: str
    index: int
    token_count: int
    source_url: Optional[str] = None


def chunk_text(
    text: str,
    chunk_size: int = 1500,
    overlap: int = 200,
    source_url: Optional[str] = None,
) -> list[Chunk]:
    """Split text into token-bounded chunks with overlap."""
    if not text.strip():
        return []

    # Split on paragraph boundaries first, then sentences
    paragraphs = re.split(r"\n{2,}", text.strip())
    chunks: list[Chunk] = []
    current_parts: list[str] = []
    current_tokens = 0
    chunk_index = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para_tokens = count_tokens(para)

        if para_tokens > chunk_size:
            # Paragraph itself is too large — split by sentences
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                sent_tokens = count_tokens(sent)
                if current_tokens + sent_tokens > chunk_size and current_parts:
                    chunk_text_str = "\n\n".join(current_parts)
                    chunks.append(Chunk(
                        text=chunk_text_str,
                        index=chunk_index,
                        token_count=current_tokens,
                        source_url=source_url,
                    ))
                    chunk_index += 1
                    # Keep overlap: last sentence(s) up to overlap tokens
                    overlap_parts: list[str] = []
                    overlap_tokens = 0
                    for part in reversed(current_parts):
                        t = count_tokens(part)
                        if overlap_tokens + t > overlap:
                            break
                        overlap_parts.insert(0, part)
                        overlap_tokens += t
                    current_parts = overlap_parts
                    current_tokens = overlap_tokens
                current_parts.append(sent)
                current_tokens += sent_tokens
        elif current_tokens + para_tokens > chunk_size and current_parts:
            chunk_text_str = "\n\n".join(current_parts)
            chunks.append(Chunk(
                text=chunk_text_str,
                index=chunk_index,
                token_count=current_tokens,
                source_url=source_url,
            ))
            chunk_index += 1
            overlap_parts = []
            overlap_tokens = 0
            for part in reversed(current_parts):
                t = count_tokens(part)
                if overlap_tokens + t > overlap:
                    break
                overlap_parts.insert(0, part)
                overlap_tokens += t
            current_parts = overlap_parts
            current_tokens = overlap_tokens
            current_parts.append(para)
            current_tokens += para_tokens
        else:
            current_parts.append(para)
            current_tokens += para_tokens

    if current_parts:
        chunks.append(Chunk(
            text="\n\n".join(current_parts),
            index=chunk_index,
            token_count=current_tokens,
            source_url=source_url,
        ))

    return chunks


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Hard-truncate text to max_tokens, preserving whole words."""
    if count_tokens(text) <= max_tokens:
        return text
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)[:max_tokens]
        return enc.decode(tokens)
    except Exception:
        return text[: max_tokens * 4]


def merge_chunks_to_limit(chunks: list[Chunk], max_tokens: int) -> str:
    """Concatenate chunks until token limit is reached."""
    parts: list[str] = []
    total = 0
    for chunk in chunks:
        if total + chunk.token_count > max_tokens:
            break
        parts.append(chunk.text)
        total += chunk.token_count
    return "\n\n---\n\n".join(parts)
