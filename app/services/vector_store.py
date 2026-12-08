"""Persistent ChromaDB storage for embedded text chunks."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.schemas.chunk import TextChunk
from app.schemas.document import StoredDocument
from app.schemas.embedding import EmbeddedChunk
from app.schemas.search import SearchResult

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
                    **({"document_id": item.document_id} if item.document_id is not None else {}),
                    **(
                        {"document_page_count": item.document_page_count}
                        if item.document_page_count is not None
                        else {}
                    ),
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
        return EmbeddedChunk(
            chunk=chunk,
            embedding=[float(value) for value in stored_embedding],
            document_id=metadata.get("document_id"),
            document_page_count=metadata.get("document_page_count"),
        )

    def count(self) -> int:
        """Return the number of records in the collection."""
        return self._collection.count()

    def list_documents(self) -> list[StoredDocument]:
        """Group records by reliable document ID, retaining legacy records safely."""
        records = self._collection.get(include=["metadatas"])
        groups: dict[tuple[str, str], dict[str, object]] = {}

        for metadata in records["metadatas"] or []:
            metadata = metadata or {}
            filename = str(metadata.get("filename") or "Unknown filename")
            document_id = metadata.get("document_id")
            group_key = ("document", str(document_id)) if document_id else ("legacy", filename)
            group = groups.setdefault(
                group_key,
                {
                    "document_id": str(document_id) if document_id else None,
                    "filename": filename,
                    "pages": set(),
                    "page_counts": set(),
                    "chunk_count": 0,
                },
            )
            pages = group["pages"]
            page_counts = group["page_counts"]
            assert isinstance(pages, set) and isinstance(page_counts, set)
            if metadata.get("page_number") is not None:
                pages.add(int(metadata["page_number"]))
            if metadata.get("document_page_count") is not None:
                page_counts.add(int(metadata["document_page_count"]))
            group["chunk_count"] = int(group["chunk_count"]) + 1

        summaries: list[StoredDocument] = []
        for group in groups.values():
            page_counts = group["page_counts"]
            pages = group["pages"]
            assert isinstance(page_counts, set) and isinstance(pages, set)
            document_id = group["document_id"]
            summaries.append(
                StoredDocument(
                    document_id=document_id,
                    filename=str(group["filename"]),
                    page_count=max(page_counts) if page_counts else len(pages),
                    chunk_count=int(group["chunk_count"]),
                    deletable=document_id is not None,
                )
            )

        return sorted(
            summaries,
            key=lambda item: (item.filename.casefold(), item.document_id or ""),
        )

    def delete_document(self, document_id: str) -> int:
        """Delete only chunks tagged with the exact reliable document ID."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id must not be empty.")

        records = self._collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        ids = [
            record_id
            for record_id, metadata in zip(records["ids"], records["metadatas"], strict=True)
            if metadata and metadata.get("document_id") == document_id
        ]
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def query_by_embedding(self, embedding: Sequence[float], top_k: int = 5) -> list[SearchResult]:
        """Query the existing collection and return matches in Chroma's order.

        The returned distance is passed through unchanged from ChromaDB. The
        collection created here uses Chroma's default L2 metric, where smaller
        distances indicate closer vectors; distance is not a similarity score.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self.count() == 0:
            return []

        response = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]

        matches: list[SearchResult] = []
        for record_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            chunk = TextChunk(
                chunk_id=record_id,
                filename=metadata["filename"],
                page_number=metadata["page_number"],
                chunk_index=metadata["chunk_index"],
                token_count=metadata["token_count"],
                text=text,
            )
            matches.append(SearchResult(chunk=chunk, distance=float(distance)))

        return matches
