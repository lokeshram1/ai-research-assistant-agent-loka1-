"""Coordinate PDF extraction, chunking, embedding, and persistent storage."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from app.core.upload_limits import MAX_FILES_PER_REQUEST
from app.services.embedding_service import EmbeddingService
from app.services.pdf_processing import MAX_PDF_SIZE_BYTES, PdfProcessingError, process_pdf
from app.services.text_chunking import chunk_documents
from app.services.vector_store import VectorStore


class UploadedPdf(Protocol):
    """The bounded-read interface used from Streamlit uploaded files."""

    name: str

    def read(self, size: int = -1) -> bytes: ...

    def seek(self, offset: int) -> int: ...


@dataclass(frozen=True)
class IngestionSuccess:
    """Summary for a PDF fully added to the searchable collection."""

    filename: str
    page_count: int
    chunk_count: int


@dataclass(frozen=True)
class IngestionError:
    """Safe, per-file error details suitable for display in the UI."""

    filename: str
    code: str
    message: str


@dataclass
class IngestionResponse:
    """Successful and failed outcomes from one upload batch."""

    successes: list[IngestionSuccess] = field(default_factory=list)
    errors: list[IngestionError] = field(default_factory=list)


class DocumentIngestionService:
    """Run the existing PDF-to-vector pipeline for each uploaded file."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()

    def ingest_uploads(self, uploads: Sequence[UploadedPdf]) -> IngestionResponse:
        """Ingest at most ten files, reading no more than the PDF size limit per file."""
        response = IngestionResponse()
        for index, upload in enumerate(uploads):
            filename = upload.name or "unnamed.pdf"
            if index >= MAX_FILES_PER_REQUEST:
                response.errors.append(
                    IngestionError(
                        filename=filename,
                        code="too_many_files",
                        message=f"A maximum of {MAX_FILES_PER_REQUEST} files may be uploaded at once.",
                    )
                )
                continue

            try:
                upload.seek(0)
                content = upload.read(MAX_PDF_SIZE_BYTES + 1)
                if len(content) > MAX_PDF_SIZE_BYTES:
                    response.errors.append(
                        IngestionError(
                            filename=filename,
                            code="file_too_large",
                            message="PDF exceeds the 20 MB per-file limit (20,000,000 bytes).",
                        )
                    )
                    continue

                document = process_pdf(filename, content)
                chunks = chunk_documents([document]).chunks
                if not chunks:
                    raise PdfProcessingError(
                        "empty_pdf", "The PDF contains no extractable text."
                    )

                embedded_chunks = self.embedding_service.embed_chunks(chunks)
                self.vector_store.add_chunks(embedded_chunks)
                response.successes.append(
                    IngestionSuccess(
                        filename=filename,
                        page_count=document.page_count,
                        chunk_count=len(chunks),
                    )
                )
            except PdfProcessingError as exc:
                response.errors.append(
                    IngestionError(filename=filename, code=exc.code, message=str(exc))
                )
            except Exception:
                # Keep implementation details and provider errors out of the UI.
                response.errors.append(
                    IngestionError(
                        filename=filename,
                        code="processing_error",
                        message="This PDF could not be added to the searchable library.",
                    )
                )

        return response

    def count_chunks(self) -> int:
        """Return the number of stored text chunks."""
        return self.vector_store.count()
