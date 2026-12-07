"""FastAPI application entry point for the AI Research Assistant."""

from fastapi import FastAPI

from app.api.upload import router as upload_router

app = FastAPI(
    title="AI Research Assistant",
    description="An API for an AI-powered research assistant.",
    version="0.1.0",
)


@app.get("/health", tags=["health"])
async def health() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "ok"}


app.include_router(upload_router)
