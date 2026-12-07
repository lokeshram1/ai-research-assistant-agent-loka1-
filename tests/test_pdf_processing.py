"""Unit tests for the PDF processing service."""

import fitz
import pytest

from app.services.pdf_processing import PdfProcessingError, process_pdf


def make_pdf(*page_texts: str) -> bytes:
    """Create a small in-memory PDF for tests."""
    pdf = fitz.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    content = pdf.tobytes()
    pdf.close()
    return content


def test_extracts_all_pages_with_one_indexed_page_numbers() -> None:
    result = process_pdf("paper.pdf", make_pdf("First page", "Second page"))

    assert result.filename == "paper.pdf"
    assert result.page_count == 2
    assert [page.page_number for page in result.pages] == [1, 2]
    assert "First page" in result.pages[0].text
    assert "Second page" in result.pages[1].text


def test_rejects_invalid_file_type() -> None:
    with pytest.raises(PdfProcessingError) as error:
        process_pdf("notes.txt", b"plain text")

    assert error.value.code == "invalid_file_type"


def test_rejects_empty_file() -> None:
    with pytest.raises(PdfProcessingError) as error:
        process_pdf("empty.pdf", b"")

    assert error.value.code == "empty_file"


def test_rejects_corrupted_pdf_content() -> None:
    with pytest.raises(PdfProcessingError) as error:
        process_pdf("broken.pdf", b"%PDF-1.7 this is not a valid PDF")

    assert error.value.code == "corrupted_pdf"


def test_rejects_pdf_with_no_extractable_text() -> None:
    with pytest.raises(PdfProcessingError) as error:
        process_pdf("image-only.pdf", make_pdf(""))

    assert error.value.code == "empty_pdf"
