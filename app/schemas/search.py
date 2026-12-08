"""Schemas for semantic search results."""

from pydantic import BaseModel, Field

from app.schemas.chunk import TextChunk


class SearchResult(BaseModel):
    """A stored chunk and its raw distance from the query vector."""

    chunk: TextChunk
    distance: float = Field(
        description=(
            "Raw ChromaDB distance using the collection's configured metric; "
            "this is not a similarity score."
        )
    )


class SearchResponse(BaseModel):
    """Natural-language query and its ordered matching chunks."""

    query: str
    results: list[SearchResult]
