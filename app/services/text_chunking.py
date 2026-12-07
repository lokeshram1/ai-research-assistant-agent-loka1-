"""Split extracted PDF page text into overlapping, source-aware chunks."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from uuid import uuid4

from app.schemas.chunk import ChunkingResponse, TextChunk
from app.schemas.pdf import PdfDocument

DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 100
CHARS_PER_ESTIMATED_TOKEN = 4
_SENTENCE_END = re.compile(r"[.!?]+(?:[\"'”’)}\]]*)?(?=\s|$)")
_WHITESPACE = re.compile(r"\s+")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def estimate_token_count(text: str) -> int:
    """Estimate token count using a documented character-length heuristic.

    This is deliberately an estimate, not a claim that characters or words map
    one-to-one to model tokens. Replace this function with a model-specific
    tokenizer when the target embedding or language model is selected.
    """
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_ESTIMATED_TOKEN)


def chunk_documents(
    documents: Sequence[PdfDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> ChunkingResponse:
    """Chunk every non-empty page while preserving document and page metadata.

    Pages are processed independently so a chunk never spans page boundaries.
    ``chunk_index`` increases from zero within each document.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    chunks: list[TextChunk] = []
    target_chars = chunk_size * CHARS_PER_ESTIMATED_TOKEN
    overlap_chars = overlap * CHARS_PER_ESTIMATED_TOKEN

    for document in documents:
        document_chunk_index = 0
        for page in document.pages:
            page_text = page.text
            if not page_text.strip():
                continue

            for chunk_text in _chunk_page(page_text, target_chars, overlap_chars):
                chunks.append(
                    TextChunk(
                        chunk_id=uuid4(),
                        filename=document.filename,
                        page_number=page.page_number,
                        chunk_index=document_chunk_index,
                        text=chunk_text,
                        token_count=estimate_token_count(chunk_text),
                    )
                )
                document_chunk_index += 1

    return ChunkingResponse(chunks=chunks)


def _chunk_page(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    """Split one page into overlapping spans, preferring natural boundaries."""
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = _find_chunk_end(text, start, target_chars)
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= text_length:
            break

        next_start = _find_overlap_start(text, start, end, overlap_chars)
        if next_start <= start:
            next_start = min(start + 1, end)
        start = next_start

    return chunks


def _find_chunk_end(text: str, start: int, target_chars: int) -> int:
    """Choose an end near the target, favoring paragraph and sentence breaks."""
    limit = min(start + target_chars, len(text))
    if limit == len(text):
        return limit

    earliest_boundary = start + target_chars // 2
    for pattern in (_PARAGRAPH_BREAK, _SENTENCE_END, _WHITESPACE):
        candidates = [
            match.end()
            for match in pattern.finditer(text, start, limit)
            if match.end() >= earliest_boundary
        ]
        if candidates:
            return candidates[-1]

    # A long unbroken string has no natural boundary; split it rather than loop.
    return limit


def _find_overlap_start(text: str, start: int, end: int, overlap_chars: int) -> int:
    """Find a word boundary near the requested overlap without skipping text."""
    if overlap_chars == 0:
        return end

    desired_start = max(start + 1, end - overlap_chars)
    preceding_whitespace = [
        match.start()
        for match in _WHITESPACE.finditer(text, start + 1, desired_start + 1)
    ]
    if preceding_whitespace:
        return preceding_whitespace[-1] + 1

    following_whitespace = _WHITESPACE.search(text, desired_start, end)
    if following_whitespace:
        return following_whitespace.end()
    return desired_start
