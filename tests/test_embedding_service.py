"""Unit tests for embedding generation using deterministic fake vectors."""

from uuid import uuid4

import pytest

from app.schemas.chunk import TextChunk
from app.schemas.embedding import EMBEDDING_DIMENSION
from app.services.embedding_service import EmbeddingService


class DeterministicModel:
    """Mock encoder whose vector values identify the input row."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int]] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> list[list[float]]:
        self.calls.append((sentences, batch_size))
        return [[float(len(text))] * EMBEDDING_DIMENSION for text in sentences]


def make_chunk(text: str, chunk_index: int = 0) -> TextChunk:
    return TextChunk(
        chunk_id=uuid4(),
        filename="research.pdf",
        page_number=4,
        chunk_index=chunk_index,
        text=text,
        token_count=max(1, len(text) // 4),
    )


def test_generates_embedding_for_one_chunk_with_expected_dimension() -> None:
    chunk = make_chunk("A research finding.")
    result = EmbeddingService(model=DeterministicModel()).embed_chunks([chunk])

    assert len(result) == 1
    assert len(result[0].embedding) == EMBEDDING_DIMENSION
    assert result[0].chunk == chunk


def test_generates_embeddings_for_multiple_chunks_in_input_order() -> None:
    model = DeterministicModel()
    chunks = [make_chunk("first", 0), make_chunk("second text", 1)]

    result = EmbeddingService(batch_size=2, model=model).embed_chunks(chunks)

    assert [item.chunk for item in result] == chunks
    assert [item.embedding[0] for item in result] == [5.0, 11.0]
    assert model.calls == [(["first", "second text"], 2)]


def test_empty_input_returns_without_calling_model() -> None:
    model = DeterministicModel()

    result = EmbeddingService(model=model).embed_chunks([])

    assert result == []
    assert model.calls == []


def test_rejects_wrong_embedding_dimension() -> None:
    class InvalidDimensionModel(DeterministicModel):
        def encode(self, sentences, **kwargs):
            return [[0.0] * (EMBEDDING_DIMENSION - 1) for _ in sentences]

    with pytest.raises(ValueError, match="384-dimensional"):
        EmbeddingService(model=InvalidDimensionModel()).embed_chunks([make_chunk("text")])


def test_rejects_non_positive_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        EmbeddingService(batch_size=0, model=DeterministicModel())
