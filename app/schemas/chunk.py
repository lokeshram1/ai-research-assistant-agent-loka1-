"""Structured models for page-preserving text chunks."""

from uuid import UUID

from pydantic import BaseModel, Field


class TextChunk(BaseModel):
    """A text segment with its original PDF source metadata."""

    chunk_id: UUID
    filename: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str
    token_count: int = Field(ge=1, description="Estimated token count, not model-tokenizer output.")


class ChunkingResponse(BaseModel):
    """All non-empty chunks generated from a set of PDF documents."""

    chunks: list[TextChunk]
