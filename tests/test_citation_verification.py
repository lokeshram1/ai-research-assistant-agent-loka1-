"""Deterministic source-reference verification tests."""

from uuid import uuid4

import pytest

from app.schemas.rag import SourceReference
from app.schemas.search import SearchResult
from app.schemas.chunk import TextChunk
from app.services.citation_verification import CitationVerificationService


def make_result(filename: str = "paper.pdf", page: int = 3, index: int = 0) -> SearchResult:
    chunk = TextChunk(
        chunk_id=uuid4(),
        filename=filename,
        page_number=page,
        chunk_index=index,
        text="A retrieved passage.",
        token_count=4,
    )
    return SearchResult(chunk=chunk, distance=0.2)


def source(filename: str = "paper.pdf", page: int = 3, *indices: int) -> SourceReference:
    return SourceReference(filename=filename, page_number=page, chunk_indices=list(indices or (0,)))


def test_valid_filename_page_and_chunk_indices_are_verified() -> None:
    citation = source("paper.pdf", 3, 0, 1)
    results = [make_result(index=0), make_result(index=1)]

    outcome = CitationVerificationService().verify("Answer", [citation], results)

    assert outcome.status == "verified"
    assert outcome.valid_citations == [citation]
    assert outcome.invalid_citations == []
    assert outcome.missing_citations == []


@pytest.mark.parametrize(
    ("citation", "expected_reason"),
    [
        (source("invented.pdf", 3), "Filename"),
        (source("paper.pdf", 99), "Page number"),
        (source("paper.pdf", 3, 42), "chunk indices"),
    ],
)
def test_invalid_filename_page_and_chunk_are_reported(citation, expected_reason) -> None:
    outcome = CitationVerificationService().verify("Answer", [citation], [make_result()])

    assert outcome.status == "failed"
    assert len(outcome.invalid_citations) == 1
    assert expected_reason in outcome.invalid_citations[0].reason
    assert outcome.valid_citations == []


def test_duplicate_citation_is_reported_as_invalid() -> None:
    citation = source("paper.pdf", 3, 0, 1)
    reordered_duplicate = source("paper.pdf", 3, 1, 0)

    outcome = CitationVerificationService().verify(
        "Answer", [citation, reordered_duplicate], [make_result(index=0), make_result(index=1)]
    )

    assert outcome.status == "failed"
    assert outcome.valid_citations == [citation]
    assert len(outcome.invalid_citations) == 1
    assert "Duplicate" in outcome.invalid_citations[0].reason


def test_missing_citations_include_retrieved_page_and_chunk() -> None:
    results = [make_result("paper.pdf", 3, 0), make_result("paper.pdf", 4, 2)]

    outcome = CitationVerificationService().verify("Answer without references", [], results)

    assert outcome.status == "missing"
    assert [(item.filename, item.page_number, item.chunk_indices) for item in outcome.missing_citations] == [
        ("paper.pdf", 3, [0]),
        ("paper.pdf", 4, [2]),
    ]


def test_partial_citation_reports_omitted_chunk_index() -> None:
    outcome = CitationVerificationService().verify(
        "Answer", [source("paper.pdf", 3, 0)], [make_result(index=0), make_result(index=1)]
    )

    assert outcome.status == "missing"
    assert outcome.missing_citations == [source("paper.pdf", 3, 1)]


def test_empty_results_and_no_citations_returns_structured_missing_status() -> None:
    outcome = CitationVerificationService().verify("An answer", [], [])

    assert outcome.status == "missing"
    assert outcome.valid_citations == []
    assert outcome.invalid_citations == []
    assert outcome.missing_citations == []
    assert "no retrieved source metadata" in outcome.explanation


def test_insufficient_information_answer_is_not_applicable() -> None:
    outcome = CitationVerificationService().verify(
        "Insufficient information.", [], [], insufficient_information=True
    )

    assert outcome.status == "not_applicable"
    assert outcome.valid_citations == []
    assert outcome.invalid_citations == []
    assert outcome.missing_citations == []


def test_verification_result_has_structured_fields_and_explanation() -> None:
    outcome = CitationVerificationService().verify("Answer", [source()], [make_result()])

    serialized = outcome.model_dump()
    assert set(serialized) == {
        "status", "valid_citations", "invalid_citations", "missing_citations", "explanation"
    }
    assert serialized["status"] == "verified"
    assert serialized["explanation"]
