"""Tests for the UI's PDF-to-vector ingestion orchestration."""

from io import BytesIO

import fitz

from app.schemas.embedding import EmbeddedChunk
from app.services.document_ingestion import DocumentIngestionService
from app.services.pdf_processing import MAX_PDF_SIZE_BYTES


class FakeUpload(BytesIO):
    def __init__(self, name: str, content: bytes) -> None:
        super().__init__(content)
        self.name = name
        self.max_read_size = 0

    def read(self, size: int = -1) -> bytes:
        self.max_read_size = max(self.max_read_size, size)
        return super().read(size)


class FakeEmbeddingService:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = []

    def embed_chunks(self, chunks):
        self.calls.append(list(chunks))
        if self.fail:
            raise RuntimeError("internal embedding detail")
        return [EmbeddedChunk(chunk=chunk, embedding=[0.0] * 384) for chunk in chunks]


class FakeVectorStore:
    def __init__(self) -> None:
        self.records = []

    def add_chunks(self, chunks):
        self.records.extend(chunks)
        return [str(item.chunk.chunk_id) for item in chunks]

    def count(self) -> int:
        return len(self.records)


def make_pdf(text: str) -> bytes:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    content = pdf.tobytes()
    pdf.close()
    return content


def test_upload_runs_existing_extraction_chunking_embedding_and_storage() -> None:
    embedding = FakeEmbeddingService()
    store = FakeVectorStore()
    service = DocumentIngestionService(embedding, store)
    upload = FakeUpload("paper.pdf", make_pdf("Research result."))

    result = service.ingest_uploads([upload])

    assert [(item.filename, item.page_count, item.chunk_count) for item in result.successes] == [
        ("paper.pdf", 1, 1)
    ]
    assert result.errors == []
    assert len(embedding.calls) == 1
    assert len(store.records) == 1
    assert store.records[0].chunk.filename == "paper.pdf"
    assert store.records[0].chunk.page_number == 1
    assert store.records[0].document_id == result.successes[0].document_id
    assert store.records[0].document_page_count == 1


def test_invalid_pdf_is_reported_without_failing_other_uploads() -> None:
    service = DocumentIngestionService(FakeEmbeddingService(), FakeVectorStore())
    result = service.ingest_uploads(
        [FakeUpload("broken.pdf", b"not a PDF"), FakeUpload("valid.pdf", make_pdf("Text"))]
    )

    assert [item.filename for item in result.successes] == ["valid.pdf"]
    assert [(item.filename, item.code) for item in result.errors] == [
        ("broken.pdf", "corrupted_pdf")
    ]


def test_oversized_file_is_bounded_and_other_files_continue() -> None:
    service = DocumentIngestionService(FakeEmbeddingService(), FakeVectorStore())
    oversized = FakeUpload("large.pdf", b"x" * (MAX_PDF_SIZE_BYTES + 100))

    result = service.ingest_uploads([oversized, FakeUpload("valid.pdf", make_pdf("Text"))])

    assert oversized.max_read_size == MAX_PDF_SIZE_BYTES + 1
    assert [item.filename for item in result.successes] == ["valid.pdf"]
    assert [(item.filename, item.code) for item in result.errors] == [
        ("large.pdf", "file_too_large")
    ]


def test_more_than_ten_uploads_reports_excess_without_processing_them() -> None:
    service = DocumentIngestionService(FakeEmbeddingService(), FakeVectorStore())
    uploads = [FakeUpload(f"{index}.txt", b"not pdf") for index in range(11)]

    result = service.ingest_uploads(uploads)

    assert len(result.errors) == 11
    assert all(item.code == "invalid_file_type" for item in result.errors[:10])
    assert result.errors[10].code == "too_many_files"
    assert uploads[10].max_read_size == 0


def test_processing_failure_is_safe_and_does_not_stop_batch() -> None:
    service = DocumentIngestionService(FakeEmbeddingService(fail=True), FakeVectorStore())

    result = service.ingest_uploads(
        [FakeUpload("one.pdf", make_pdf("One")), FakeUpload("two.pdf", make_pdf("Two"))]
    )

    assert result.successes == []
    assert [item.code for item in result.errors] == ["processing_error", "processing_error"]
    assert all("internal" not in item.message for item in result.errors)


def test_chunk_count_reads_vector_store_count() -> None:
    store = FakeVectorStore()
    service = DocumentIngestionService(FakeEmbeddingService(), store)
    store.records.extend([object(), object()])

    assert service.count_chunks() == 2
