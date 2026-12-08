"""Schemas for vectors associated with their source text chunks."""

from pydantic import BaseModel, Field

from app.schemas.chunk import TextChunk

EMBEDDING_DIMENSION = 384


class EmbeddedChunk(BaseModel):
    """A source chunk paired with its sentence-transformer vector."""

    chunk: TextChunk
    embedding: list[float] = Field(
        min_length=EMBEDDING_DIMENSION,
        max_length=EMBEDDING_DIMENSION,
        description="all-MiniLM-L6-v2 embedding vector (384 dimensions).",
    )
    document_id: str | None = None
    document_page_count: int | None = Field(default=None, ge=1)
