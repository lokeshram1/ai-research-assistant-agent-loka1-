"""PDF upload endpoint."""

from fastapi import APIRouter, File, UploadFile

from app.core.upload_limits import MAX_FILES_PER_REQUEST
from app.schemas.pdf import PdfFileError, UploadResponse
from app.services.pdf_processing import MAX_PDF_SIZE_BYTES, PdfProcessingError, process_pdf

router = APIRouter(tags=["documents"])


@router.post("/upload", response_model=UploadResponse)
async def upload_pdfs(files: list[UploadFile] = File(...)) -> UploadResponse:
    """Extract text from each uploaded PDF, reporting errors per file."""
    documents = []
    errors = []

    for index, upload in enumerate(files):
        filename = upload.filename or ""
        try:
            if index >= MAX_FILES_PER_REQUEST:
                errors.append(
                    PdfFileError(
                        filename=filename,
                        code="too_many_files",
                        message=f"A maximum of {MAX_FILES_PER_REQUEST} files may be uploaded per request.",
                    )
                )
                continue

            content = await upload.read(MAX_PDF_SIZE_BYTES + 1)
            if len(content) > MAX_PDF_SIZE_BYTES:
                errors.append(
                    PdfFileError(
                        filename=filename,
                        code="file_too_large",
                        message="PDF exceeds the 20 MB per-file limit (20,000,000 bytes).",
                    )
                )
                continue

            documents.append(process_pdf(filename, content))
        except PdfProcessingError as exc:
            errors.append(PdfFileError(filename=filename, code=exc.code, message=str(exc)))
        finally:
            await upload.close()

    return UploadResponse(documents=documents, errors=errors)
