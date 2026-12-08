"""Structured response models for retrieval-augmented generation."""

from typing import Literal

from pydantic import BaseModel, Field

class SourceReference(BaseModel):
    """A unique document page with the retrieved chunks that support an answer."""

    filename: str
    page_number: int = Field(ge=1)
    chunk_indices: list[int] = Field(min_length=1)


class InvalidCitation(BaseModel):
    """A citation reference that does not match retrieved chunk metadata."""

    citation: SourceReference
    reason: str


class CitationVerificationResult(BaseModel):
    """Validation outcome for source references against retrieved chunks."""

    status: Literal["verified", "failed", "missing", "not_applicable"]
    valid_citations: list[SourceReference] = Field(default_factory=list)
    invalid_citations: list[InvalidCitation] = Field(default_factory=list)
    missing_citations: list[SourceReference] = Field(default_factory=list)
    explanation: str


class RAGResponse(BaseModel):
    """Generated answer and source references derived from retrieved passages."""

    question: str
    answer: str
    sources: list[SourceReference]
    verification: CitationVerificationResult | None = None
