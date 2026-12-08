"""Schemas for document-level vector-store management."""

from pydantic import BaseModel, Field


class StoredDocument(BaseModel):
    """Summary of an indexed PDF and whether it can be safely deleted."""

    document_id: str | None = None
    filename: str
    page_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    deletable: bool
