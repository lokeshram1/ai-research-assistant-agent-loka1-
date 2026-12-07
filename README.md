# AI Research Assistant

A Python project for an AI research assistant built around FastAPI, Anthropic's
Claude API, LangGraph, ChromaDB, and Streamlit. The API currently provides a
health check and a modular PDF text ingestion endpoint. AI workflows,
embeddings, vector storage, and user interface features are not implemented.

## Project layout

```text
.
├── app/
│   ├── agent/        # Future LangGraph workflows
│   ├── api/          # API routers, including PDF upload
│   ├── core/         # Future settings and shared application setup
│   ├── schemas/      # API response models
│   ├── services/     # PDF validation and extraction logic
│   └── vectorstore/  # Future ChromaDB integration
├── data/             # Local development data (ignored by Git)
├── main.py           # FastAPI application entry point
├── requirements.txt  # Python runtime dependencies
├── tests/            # Service and API tests
└── .gitignore        # Files excluded from version control
```

AI workflows, embeddings, ChromaDB integration, and Streamlit functionality
remain future work.

## Run the API

Use Python 3.11 or newer. In a virtual environment, install dependencies with
`pip install -r requirements.txt`, then start the development server with:

```bash
uvicorn main:app --reload
```

The health endpoint is available at `http://127.0.0.1:8000/health`. Upload one
or more files to `POST http://127.0.0.1:8000/upload` using multipart form data
with the field name `files`. The response contains `documents` with each
filename, page count, page number, and extracted text, plus an `errors` list
for files that could not be processed. One file's failure does not discard
other successful documents. Each PDF is limited to 20 MB (20,000,000 bytes),
and at most 10 files are processed per request; additional files receive a
`too_many_files` error. Oversized files receive a `file_too_large` error.
Interactive API documentation is available at
`http://127.0.0.1:8000/docs`.

## Run tests

With the dependencies installed, run `pytest` from the project root. Tests
cover multi-page extraction, page numbering, valid and invalid uploads, empty
and corrupted PDFs, oversized files, the per-request file limit, and
preservation of the health endpoint.
