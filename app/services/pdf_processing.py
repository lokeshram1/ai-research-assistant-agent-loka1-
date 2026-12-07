"""PDF validation and text extraction using PyMuPDF."""

from pathlib import Path

import fitz

from app.schemas.pdf import PdfDocument, PdfPage

MAX_PDF_SIZE_BYTES = 20_000_000


class PdfProcessingError(Exception):
    """Expected per-file failure with a stable API error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def process_pdf(filename: str, content: bytes) -> PdfDocument:
    """Validate and extract text from all pages of one uploaded PDF."""
    if Path(filename).suffix.lower() != ".pdf":
        raise PdfProcessingError("invalid_file_type", "Only PDF files are accepted.")
    if not content:
        raise PdfProcessingError("empty_file", "The uploaded file is empty.")
    if b"%PDF-" not in content[:1024]:
        raise PdfProcessingError("corrupted_pdf", "The file does not contain a valid PDF header.")

    try:
        with fitz.open(stream=content, filetype="pdf") as pdf:
            if pdf.page_count == 0:
                raise PdfProcessingError("empty_pdf", "The PDF contains no pages.")

            pages = [
                PdfPage(page_number=page_index + 1, text=page.get_text("text"))
                for page_index, page in enumerate(pdf)
            ]
    except PdfProcessingError:
        raise
    except (fitz.FileDataError, fitz.EmptyFileError, OSError, RuntimeError, ValueError) as exc:
        raise PdfProcessingError("corrupted_pdf", "The PDF could not be opened or read.") from exc

    if not any(page.text.strip() for page in pages):
        raise PdfProcessingError("empty_pdf", "The PDF contains no extractable text.")

    return PdfDocument(filename=filename, page_count=len(pages), pages=pages)
