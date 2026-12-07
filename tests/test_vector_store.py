"""Persistent vector-store tests using temporary ChromaDB directories."""

from uuid import uuid4

import pytest

from app.schemas.chunk import TextChunk
from app.schemas.embedding import EMBEDDING_DIMENSION, EmbeddedChunk
from app.services.vector_store import COLLECTION_NAME, VectorStore


@pytest.fixture
def vector_store(tmp_path):
    """Use isolated on-disk storage for every test."""
    return VectorStore(persist_directory=tmp_path / "chroma_db")


def make_embedded_chunk(text: str, index: int = 0) -> EmbeddedChunk:
    chunk = TextChunk(
        chunk_id=uuid4(),
        filename="study.pdf",
        page_number=7,
        chunk_index=index,
        text=text,
        token_count=max(1, len(text) // 4),
    )
    vector = [float(index + 1)] * EMBEDDING_DIMENSION
    return EmbeddedChunk(chunk=chunk, embedding=vector)


def test_collection_uses_expected_name_and_inserts_batch(vector_store) -> None:
    records = [make_embedded_chunk("First chunk", 0), make_embedded_chunk("Second chunk", 1)]

    ids = vector_store.add_chunks(records)

    assert ids == [str(record.chunk.chunk_id) for record in records]
    assert vector_store.count() == 2
    assert COLLECTION_NAME == "research_documents"


def test_stored_metadata_and_text_are_preserved(vector_store) -> None:
    record = make_embedded_chunk("Source text", 3)
    vector_store.add_chunks([record])

    stored = vector_store.get_by_id(str(record.chunk.chunk_id))

    assert stored is not None
    assert stored.chunk.filename == "study.pdf"
    assert stored.chunk.page_number == 7
    assert stored.chunk.chunk_index == 3
    assert stored.chunk.text == "Source text"
    assert stored.chunk.token_count == record.chunk.token_count
    assert stored.embedding == record.embedding


def test_retrieves_unknown_id_as_none(vector_store) -> None:
    assert vector_store.get_by_id(str(uuid4())) is None


def test_upsert_does_not_duplicate_same_chunk_id(vector_store) -> None:
    original = make_embedded_chunk("Original text")
    updated = original.model_copy(
        update={"chunk": original.chunk.model_copy(update={"text": "Updated text"})}
    )

    vector_store.add_chunks([original])
    vector_store.add_chunks([updated])

    assert vector_store.count() == 1
    stored = vector_store.get_by_id(str(original.chunk.chunk_id))
    assert stored is not None
    assert stored.chunk.text == "Updated text"


def test_empty_batch_is_safe(vector_store) -> None:
    assert vector_store.add_chunks([]) == []
    assert vector_store.count() == 0
