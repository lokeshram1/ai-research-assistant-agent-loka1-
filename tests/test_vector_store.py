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


def test_lists_documents_with_page_and_chunk_counts(vector_store) -> None:
    chunk_a1 = make_embedded_chunk("Source one", 0).model_copy(
        update={"document_id": "doc-a", "document_page_count": 9}
    )
    chunk_a2 = make_embedded_chunk("Source two", 1).model_copy(
        update={"document_id": "doc-a", "document_page_count": 9}
    )
    chunk_b = make_embedded_chunk("Other file", 0).model_copy(
        update={
            "chunk": make_embedded_chunk("Other file", 0).chunk.model_copy(
                update={"filename": "other.pdf"}
            ),
            "document_id": "doc-b",
            "document_page_count": 4,
        }
    )
    vector_store.add_chunks([chunk_a1, chunk_a2, chunk_b])

    documents = vector_store.list_documents()

    assert [(doc.document_id, doc.filename, doc.page_count, doc.chunk_count, doc.deletable) for doc in documents] == [
        ("doc-b", "other.pdf", 4, 1, True),
        ("doc-a", "study.pdf", 9, 2, True),
    ]


def test_delete_document_removes_only_records_with_that_id(vector_store) -> None:
    same_name_a = make_embedded_chunk("A", 0).model_copy(
        update={"document_id": "doc-a", "document_page_count": 1}
    )
    same_name_b = make_embedded_chunk("B", 0).model_copy(
        update={"document_id": "doc-b", "document_page_count": 1}
    )
    unrelated = make_embedded_chunk("C", 0).model_copy(
        update={
            "chunk": make_embedded_chunk("C", 0).chunk.model_copy(update={"filename": "other.pdf"}),
            "document_id": "doc-c",
            "document_page_count": 1,
        }
    )
    vector_store.add_chunks([same_name_a, same_name_b, unrelated])

    deleted = vector_store.delete_document("doc-a")

    assert deleted == 1
    assert vector_store.count() == 2
    remaining = vector_store.list_documents()
    assert {item.document_id for item in remaining} == {"doc-b", "doc-c"}
    assert vector_store.delete_document("not-a-document") == 0


def test_legacy_records_without_document_ids_are_listed_but_not_deletable(vector_store) -> None:
    legacy = make_embedded_chunk("Legacy record")
    vector_store.add_chunks([legacy])

    documents = vector_store.list_documents()

    assert len(documents) == 1
    assert documents[0].document_id is None
    assert documents[0].deletable is False
    assert vector_store.delete_document("study.pdf") == 0
    assert vector_store.count() == 1
