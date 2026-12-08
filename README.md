# AI Research Assistant

A local research assistant for uploading PDFs, searching their contents, and getting grounded answers with page-level sources and deterministic citation-reference checks.

## Architecture

```text
Streamlit UI
  ├─ Upload workflow: PyMuPDF → page-aware chunking → Sentence Transformers → ChromaDB
  └─ Question workflow: LangGraph → semantic search → context builder → OpenAI Responses API
                                                      └→ citation verification against retrieved chunks

FastAPI
  ├─ GET /health
  └─ POST /upload (PDF extraction API)
```

The Streamlit UI uses the existing backend services directly. It does not duplicate PDF extraction, chunking, embedding, retrieval, RAG generation, or citation validation. The FastAPI upload endpoint remains available for extraction-only integrations.

## Tech stack

- Python 3.11+
- FastAPI and Uvicorn
- PyMuPDF for PDF validation and text extraction
- Sentence Transformers (`all-MiniLM-L6-v2`) for local CPU embeddings
- ChromaDB for persistent local vector storage
- LangGraph for RAG workflow orchestration
- OpenAI Python SDK and Responses API for answer generation
- Streamlit for the user interface
- Pytest for automated tests

## Installation

Create and activate a virtual environment, then install the declared dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The embedding model may be downloaded the first time the upload workflow initializes it. Inference uses the CPU by default.

## Environment configuration

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` to your own key. The `.env` file is ignored by Git; do not commit it.

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-6-luna
OPENAI_MAX_OUTPUT_TOKENS=1000
```

The model and output-token settings have defaults. Optional settings include `EMBEDDING_MODEL_NAME` and `CHROMA_DB_PATH`; by default, ChromaDB data is stored in `data/chroma_db/`. Operating-system environment variables take precedence over `.env` values.

## Run the applications

Run the Streamlit interface from the project root. This version is intended for
a single-user local environment, not public multi-user deployment:

```powershell
streamlit run streamlit_app.py
```

To run the FastAPI service separately, use another terminal:

```powershell
uvicorn main:app --reload
```

FastAPI health check: `http://127.0.0.1:8000/health`

PDF extraction endpoint: `POST http://127.0.0.1:8000/upload` with multipart field `files`

Interactive API docs: `http://127.0.0.1:8000/docs`

## Use the Streamlit interface

1. In the sidebar, enter an optional API key and choose a verified text model or enter a custom model ID. The key remains in active Streamlit session memory only. **Clear API Key** removes it; with the field blank, the app uses `OPENAI_API_KEY` from the process environment or `.env`.
2. Select **Test Connection** to send a minimal Responses API request with the selected model. This calls OpenAI and may incur a small usage charge. Automated tests mock this request.
3. In **Document library**, choose PDFs and select **Index PDFs**. The UI extracts text, creates page-preserving chunks, generates embeddings, and stores them in ChromaDB. Successful files and per-file errors are shown separately.
4. In **Research chat**, ask a question and review the answer, source filename/page/chunk references, and citation-reference verification. Follow-ups use a bounded excerpt of the latest exchange when the question is ambiguous. **Clear Chat** removes the current conversation from the active session.
5. To remove a PDF, select **Delete** and confirm. Newly indexed files have unique document IDs, so deletion removes only their chunks. Existing records without reliable IDs remain visible but cannot be deleted from the UI.

Each PDF is limited to 20,000,000 bytes and at most 10 files are processed per batch. Invalid, corrupted, and text-empty PDFs receive per-file errors. Questions require at least one indexed chunk. ChromaDB data persists locally between runs. This local version does not provide authentication or per-user document isolation.

Citation verification checks that structured filename, page, and chunk references match retrieved chunks. It does not independently prove that every factual statement in the generated answer is supported by those chunks.

## Run tests

From the project root:

```powershell
pytest -q
```

Tests cover PDF extraction and upload limits, chunking, embeddings, ChromaDB storage, semantic search, RAG and graph orchestration, citation verification, and the Streamlit upload/question workflow helpers. OpenAI generation and expensive embedding work are mocked in tests; the suite makes no paid API calls.
