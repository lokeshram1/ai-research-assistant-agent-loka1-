"""CPU-friendly embedding generation for source-aware text chunks."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Protocol, Sequence

from app.schemas.embedding import EMBEDDING_DIMENSION, EmbeddedChunk
from app.schemas.chunk import TextChunk

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 8
DEFAULT_DEVICE = "cpu"


class EmbeddingModel(Protocol):
    """The small model interface used by this service and its test doubles."""

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Any: ...


@lru_cache(maxsize=1)
def _load_cached_model(model_name: str, device: str) -> EmbeddingModel:
    """Load and cache a single model instance for the requested configuration."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required to load the embedding model."
        ) from exc

    return SentenceTransformer(model_name, device=device)


def load_embedding_model(
    model_name: str | None = None,
    device: str = DEFAULT_DEVICE,
) -> EmbeddingModel:
    """Initialize the configured model separately from embedding generation.

    The model name can be configured with ``EMBEDDING_MODEL_NAME``. The default
    device is CPU, and repeated calls reuse the cached model instance.
    """
    configured_name = model_name or os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_MODEL_NAME)
    return _load_cached_model(configured_name, device)


class EmbeddingService:
    """Generate fixed-size embeddings and retain each source chunk alongside."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        device: str = DEFAULT_DEVICE,
        model: EmbeddingModel | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        self.batch_size = batch_size
        self.model = model if model is not None else load_embedding_model(model_name, device)

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> list[EmbeddedChunk]:
        """Encode chunks in small batches, preserving input order and metadata."""
        if not chunks:
            return []

        vectors = self._encode_texts([chunk.text for chunk in chunks])
        return [
            EmbeddedChunk(chunk=chunk, embedding=vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

    def embed_query(self, query: str) -> list[float]:
        """Encode one search query with the same model and settings as chunks."""
        if not query.strip():
            raise ValueError("query must not be empty or whitespace-only.")
        return self._encode_texts([query])[0]

    def _encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Run and validate model output for an ordered batch of texts."""
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        rows = vectors.tolist() if hasattr(vectors, "tolist") else list(vectors)
        if len(rows) != len(texts):
            raise ValueError("The embedding model returned a different number of vectors than inputs.")

        normalized_vectors: list[list[float]] = []
        for row in rows:
            vector = row.tolist() if hasattr(row, "tolist") else list(row)
            if len(vector) != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Expected {EMBEDDING_DIMENSION}-dimensional embeddings; got {len(vector)}."
                )
            normalized_vectors.append([float(value) for value in vector])

        return normalized_vectors
