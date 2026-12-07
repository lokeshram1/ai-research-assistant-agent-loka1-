"""Persistent ChromaDB storage for embedded text chunks."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.schemas.chunk import TextChunk
from app.schemas.embedding import EmbeddedChunk

COLLECTION_NAME = "research_documents"
DEFAULT_STORAGE_PATH = Path(__file__).resolve().parents[2] / "data" / "chroma_db"


class VectorStore:
    """Persist and retrieve chunk records from a local ChromaDB collection."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        """Create or open a persistent collection.

        The path can be supplied directly or configured with ``CHROMA_DB_PATH``.
        By default the database lives in the project ``data/chroma_db`` folder.
        """
        configured_path = persist_directory or os.getenv("CHROMA_DB_PATH") or DEFAULT_STORAGE_PATH
        self.persist_directory = Path(configured_path).expanduser().resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        import chromadb

        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: Sequence[EmbeddedChunk]) -> list[str]:
        """Insert or replace a batch, using each source chunk ID as its record ID."""
        if not chunks:
            return []

        ids = [str(item.chunk.chunk_id) for item in chunks]
        self._collection.upsert(
            ids=ids,
            documents=[item.chunk.text for item in chunks],
            embeddings=[item.embedding for item in chunks],
            metadatas=[
                {
                    "filename": item.chunk.filename,
                    "page_number": item.chunk.page_number,
                    "chunk_index": item.chunk.chunk_index,
                    "token_count": item.chunk.token_count,
                }
                for item in chunks
            ],
        )
        return ids

    def get_by_id(self, chunk_id: str) -> EmbeddedChunk | None:
        """Retrieve one stored chunk and its embedding, or return ``None``."""
        record = self._collection.get(
            ids=[chunk_id],
            include=["documents", "embeddings", "metadatas"],
        )
        if not record["ids"]:
            return None

        metadata: dict[str, Any] = record["metadatas"][0] or {}
        stored_text = record["documents"][0] or ""
        stored_embedding = record["embeddings"][0]
        if hasattr(stored_embedding, "tolist"):
            stored_embedding = stored_embedding.tolist()

        chunk = TextChunk(
            chunk_id=record["ids"][0],
            filename=metadata["filename"],
            page_number=metadata["page_number"],
            chunk_index=metadata["chunk_index"],
            token_count=metadata["token_count"],
            text=stored_text,
        )
        return EmbeddedChunk(chunk=chunk, embedding=[float(value) for value in stored_embedding])

    def count(self) -> int:
        """Return the number of records in the collection."""
        return self._collection.count()
