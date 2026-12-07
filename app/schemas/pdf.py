"""Structured response models for PDF ingestion."""

from pydantic import BaseModel


class PdfPage(BaseModel):
    """Text extracted from a single, 1-indexed PDF page."""

    page_number: int
    text: str


class PdfDocument(BaseModel):
    """Extracted content and source metadata for one PDF."""

    filename: str
    page_count: int
    pages: list[PdfPage]


class PdfFileError(BaseModel):
    """A processing failure associated with one uploaded file."""

    filename: str
    code: str
    message: str


class UploadResponse(BaseModel):
    """Batch result containing successful documents and file-level errors."""

    documents: list[PdfDocument]
    errors: list[PdfFileError]
