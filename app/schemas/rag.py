"""Structured response models for retrieval-augmented generation."""

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """A unique document page with the retrieved chunks that support an answer."""

    filename: str
    page_number: int = Field(ge=1)
    chunk_indices: list[int] = Field(min_length=1)


class RAGResponse(BaseModel):
    """Generated answer and source references derived from retrieved passages."""

    question: str
    answer: str
    sources: list[SourceReference]
