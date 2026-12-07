"""API tests for multi-file PDF uploads."""

import fitz
from fastapi.testclient import TestClient

import app.api.upload as upload_api
from main import app

client = TestClient(app)


def make_pdf(text: str) -> bytes:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    content = pdf.tobytes()
    pdf.close()
    return content


def test_health_endpoint_is_preserved() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_uploads_multiple_pdfs_and_reports_invalid_file_individually() -> None:
    response = client.post(
        "/upload",
        files=[
            ("files", ("one.pdf", make_pdf("One"), "application/pdf")),
            ("files", ("two.pdf", make_pdf("Two"), "application/pdf")),
            ("files", ("readme.txt", b"not a PDF", "text/plain")),
        ],
    )

    assert response.status_code == 200
    body = response.json()
    assert [document["filename"] for document in body["documents"]] == ["one.pdf", "two.pdf"]
    assert [document["pages"][0]["page_number"] for document in body["documents"]] == [1, 1]
    assert body["errors"][0]["filename"] == "readme.txt"
    assert body["errors"][0]["code"] == "invalid_file_type"


def test_upload_returns_file_errors_without_discarding_valid_documents() -> None:
    response = client.post(
        "/upload",
        files=[
            ("files", ("valid.pdf", make_pdf("Available text"), "application/pdf")),
            ("files", ("broken.pdf", b"not a PDF", "application/pdf")),
        ],
    )

    assert response.status_code == 200
    body = response.json()
    assert len(body["documents"]) == 1
    assert body["documents"][0]["filename"] == "valid.pdf"
    assert body["errors"][0]["code"] == "corrupted_pdf"


def test_oversized_upload_returns_structured_error_and_keeps_valid_file(monkeypatch) -> None:
    valid_pdf = make_pdf("Within the limit")
    monkeypatch.setattr(upload_api, "MAX_PDF_SIZE_BYTES", len(valid_pdf))

    response = client.post(
        "/upload",
        files=[
            ("files", ("valid.pdf", valid_pdf, "application/pdf")),
            ("files", ("large.pdf", valid_pdf + b"x", "application/pdf")),
        ],
    )

    assert response.status_code == 200
    body = response.json()
    assert [document["filename"] for document in body["documents"]] == ["valid.pdf"]
    assert body["errors"][0]["filename"] == "large.pdf"
    assert body["errors"][0]["code"] == "file_too_large"
    assert "20 MB" in body["errors"][0]["message"]


def test_request_over_file_limit_processes_first_ten_and_reports_the_rest() -> None:
    files = [
        ("files", (f"paper-{index}.pdf", make_pdf(f"Paper {index}"), "application/pdf"))
        for index in range(1, 12)
    ]

    response = client.post("/upload", files=files)

    assert response.status_code == 200
    body = response.json()
    assert len(body["documents"]) == 10
    assert [error["filename"] for error in body["errors"]] == ["paper-11.pdf"]
    assert body["errors"][0]["code"] == "too_many_files"
