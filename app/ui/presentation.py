"""Convert service response models into display-ready UI data."""

from typing import Any


def build_answer_display(state: dict[str, Any]) -> dict[str, Any]:
    """Select answer, source, and verification fields for the Streamlit view."""
    sources = []
    for source in state.get("sources", []):
        sources.append(
            {
                "filename": source.filename,
                "page_number": source.page_number,
                "chunk_indices": list(source.chunk_indices),
            }
        )

    verification = state.get("verification")
    return {
        "answer": state.get("answer", ""),
        "sources": sources,
        "verification": verification.model_dump() if verification is not None else None,
    }
