"""Search service tests using deterministic query embeddings and local ChromaDB."""

from uuid import uuid4

import pytest

from app.schemas.chunk import TextChunk
from app.schemas.embedding import EMBEDDING_DIMENSION, EmbeddedChunk
from app.services.search_service import SearchService
from app.services.vector_store import VectorStore


class FakeEmbeddingService:
    """Record query text and return a deterministic 384-dimensional vector."""

    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = vector or [1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return self.vector


@pytest.fixture
def vector_store(tmp_path) -> VectorStore:
    """Create the existing persistent collection in isolated temporary storage."""
    return VectorStore(persist_directory=tmp_path / "search_chroma")


def make_record(
    text: str,
    filename: str,
    page_number: int,
    chunk_index: int,
    vector: list[float],
) -> EmbeddedChunk:
    chunk = TextChunk(
        chunk_id=uuid4(),
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        token_count=max(1, len(text) // 4),
    )
    return EmbeddedChunk(chunk=chunk, embedding=vector)


def seed_records(store: VectorStore) -> list[EmbeddedChunk]:
    """Insert vectors with known L2 ordering for deterministic search tests."""
    records = [
        make_record("Distant result", "far.pdf", 8, 0, [-1.0] + [0.0] * 383),
        make_record("Closest result", "near.pdf", 3, 2, [1.0] + [0.0] * 383),
        make_record("Middle result", "middle.pdf", 5, 1, [0.0] * 384),
    ]
    store.add_chunks(records)
    return records


def test_search_generates_query_embedding_and_returns_relevant_order(vector_store) -> None:
    embedder = FakeEmbeddingService()
    seed_records(vector_store)

    response = SearchService(embedder, vector_store).search("  research question  ")

    assert embedder.queries == ["research question"]
    assert [result.chunk.text for result in response.results] == [
        "Closest result",
        "Middle result",
        "Distant result",
    ]
    assert [result.distance for result in response.results] == sorted(
        result.distance for result in response.results
    )


def test_top_k_is_configurable(vector_store) -> None:
    seed_records(vector_store)
    service = SearchService(FakeEmbeddingService(), vector_store, top_k=2)

    response = service.search("query")

    assert len(response.results) == 2


def test_top_k_can_be_overridden_per_search(vector_store) -> None:
    seed_records(vector_store)
    service = SearchService(FakeEmbeddingService(), vector_store)

    response = service.search("query", top_k=1)

    assert len(response.results) == 1


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_or_whitespace_query_is_rejected(vector_store, query: str) -> None:
    service = SearchService(FakeEmbeddingService(), vector_store)

    with pytest.raises(ValueError, match="query"):
        service.search(query)


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_is_rejected(vector_store, top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k"):
        SearchService(FakeEmbeddingService(), vector_store, top_k=top_k)

    service = SearchService(FakeEmbeddingService(), vector_store)
    with pytest.raises(ValueError, match="top_k"):
        service.search("query", top_k=top_k)


def test_empty_collection_returns_no_results_without_embedding_query(vector_store) -> None:
    embedder = FakeEmbeddingService()
    response = SearchService(embedder, vector_store).search("new query")

    assert response.query == "new query"
    assert response.results == []
    assert embedder.queries == []


def test_search_preserves_source_metadata_from_existing_vector_store(vector_store) -> None:
    records = seed_records(vector_store)
    expected = next(record.chunk for record in records if record.chunk.text == "Closest result")

    response = SearchService(FakeEmbeddingService(), vector_store).search("query", top_k=1)
    match = response.results[0]

    assert match.chunk.filename == expected.filename
    assert match.chunk.page_number == expected.page_number
    assert match.chunk.chunk_index == expected.chunk_index
    assert match.chunk.chunk_id == expected.chunk_id
    assert match.chunk.text == expected.text
    assert match.distance == 0.0


def test_uses_the_existing_vector_store_query_method(vector_store, monkeypatch) -> None:
    embedder = FakeEmbeddingService()
    seed_records(vector_store)
    seen: dict[str, object] = {}
    original_query = vector_store.query_by_embedding

    def recording_query(embedding, top_k=5):
        seen["embedding"] = list(embedding)
        seen["top_k"] = top_k
        return original_query(embedding, top_k)

    monkeypatch.setattr(vector_store, "query_by_embedding", recording_query)
    SearchService(embedder, vector_store).search("query", top_k=2)

    assert seen["embedding"] == embedder.vector
    assert seen["top_k"] == 2
