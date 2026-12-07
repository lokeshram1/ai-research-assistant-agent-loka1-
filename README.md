# AI Research Assistant

A Python project scaffold for an AI research assistant built around FastAPI,
Anthropic's Claude API, LangGraph, ChromaDB, and Streamlit. The project is
currently initialized with a small health-check API; AI workflows, document
ingestion, and user interface features have not been implemented yet.

## Project layout

```text
.
├── app/
│   ├── agent/        # Future LangGraph workflows
│   ├── api/          # Future API routers and HTTP dependencies
│   ├── core/         # Future settings and shared application setup
│   ├── schemas/      # Future request and response models
│   ├── services/     # Future application use cases
│   └── vectorstore/  # Future ChromaDB integration
├── data/             # Local development data (ignored by Git)
├── tests/            # Automated tests
├── main.py           # FastAPI application entry point
├── requirements.txt  # Python runtime dependencies
└── .gitignore        # Files excluded from version control
```

The `app/` directories are reserved for future modules. No AI, PDF, database,
or Streamlit functionality is included yet.

## Run the API

Use Python 3.11 or newer. In a virtual environment, install dependencies with
`pip install -r requirements.txt`, then start the development server with:

```bash
uvicorn main:app --reload
```

The health endpoint is available at `http://127.0.0.1:8000/health`. Interactive
API documentation is available at `http://127.0.0.1:8000/docs`.
