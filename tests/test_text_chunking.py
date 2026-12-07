"""Tests for text chunking and PDF source metadata preservation."""

from uuid import UUID

import pytest

from app.schemas.pdf import PdfDocument, PdfPage
from app.services.text_chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    chunk_documents,
    estimate_token_count,
)


def make_document(filename: str, *page_texts: str) -> PdfDocument:
    """Build extracted PDF data without invoking the PDF parser."""
    return PdfDocument(
        filename=filename,
        page_count=len(page_texts),
        pages=[PdfPage(page_number=index, text=text) for index, text in enumerate(page_texts, 1)],
    )


def make_long_text(sentence_count: int = 80) -> str:
    """Return enough sentence-bounded text to require several chunks."""
    return " ".join(
        f"Research sentence {index} describes a useful finding and its context."
        for index in range(sentence_count)
    )


def test_short_text_fits_in_one_chunk() -> None:
    document = make_document("short.pdf", "A short research note.")

    result = chunk_documents([document])

    assert len(result.chunks) == 1
    assert result.chunks[0].text == "A short research note."
    assert result.chunks[0].token_count == estimate_token_count(result.chunks[0].text)


def test_long_text_produces_multiple_chunks() -> None:
    result = chunk_documents([make_document("long.pdf", make_long_text())])

    assert len(result.chunks) > 1


def test_consecutive_chunks_have_the_requested_approximate_overlap() -> None:
    result = chunk_documents([make_document("overlap.pdf", make_long_text())])

    first, second = result.chunks[:2]
    shared_prefix_length = max(
        length
        for length in range(1, min(len(first.text), len(second.text)) + 1)
        if first.text.endswith(second.text[:length])
    )
    shared_text = second.text[:shared_prefix_length]
    shared_tokens = estimate_token_count(shared_text)
    assert DEFAULT_OVERLAP - 25 <= shared_tokens <= DEFAULT_OVERLAP + 25


def test_filename_and_original_page_number_are_preserved() -> None:
    result = chunk_documents([make_document("source.pdf", "", make_long_text(45))])

    assert result.chunks
    assert {chunk.filename for chunk in result.chunks} == {"source.pdf"}
    assert {chunk.page_number for chunk in result.chunks} == {2}


def test_chunk_ids_are_unique() -> None:
    result = chunk_documents([make_document("ids.pdf", make_long_text())])

    ids = [chunk.chunk_id for chunk in result.chunks]
    assert len(ids) == len(set(ids))
    assert all(isinstance(chunk_id, UUID) for chunk_id in ids)


def test_empty_pages_are_skipped_without_shifting_page_numbers() -> None:
    result = chunk_documents([make_document("empty-pages.pdf", "", "   \n", "Text on page three.")])

    assert len(result.chunks) == 1
    assert result.chunks[0].page_number == 3
    assert result.chunks[0].text == "Text on page three."


def test_multiple_pages_are_chunked_independently() -> None:
    document = make_document("multi.pdf", make_long_text(40), make_long_text(40))

    result = chunk_documents([document])

    assert {chunk.page_number for chunk in result.chunks} == {1, 2}
    assert [chunk.chunk_index for chunk in result.chunks] == list(range(len(result.chunks)))
    for page_number in (1, 2):
        page_chunks = [chunk for chunk in result.chunks if chunk.page_number == page_number]
        assert len(page_chunks) >= 1


def test_chunks_stay_near_the_configured_size() -> None:
    result = chunk_documents([make_document("sized.pdf", make_long_text())])

    assert DEFAULT_CHUNK_SIZE == 500
    assert DEFAULT_OVERLAP == 100
    assert all(chunk.token_count <= DEFAULT_CHUNK_SIZE for chunk in result.chunks)
    assert all(chunk.token_count > 0 for chunk in result.chunks)


def test_chunking_parameters_are_validated() -> None:
    document = make_document("config.pdf", "A note.")

    for chunk_size, overlap in ((0, 0), (10, -1), (10, 10)):
        with pytest.raises(ValueError):
            chunk_documents([document], chunk_size=chunk_size, overlap=overlap)
