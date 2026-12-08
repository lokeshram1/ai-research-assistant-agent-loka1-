"""Small UI workflow adapters around the existing LangGraph workflow."""

from typing import Any, Protocol


class GraphWorkflow(Protocol):
    """The invocation interface exposed by the compiled LangGraph workflow."""

    def invoke(self, state: dict[str, str]) -> dict[str, Any]: ...


class NoDocumentsAvailableError(ValueError):
    """Raised when a question is submitted before any chunks are stored."""


def submit_question(question: str, document_count: int, workflow: GraphWorkflow) -> dict[str, Any]:
    """Validate UI input and invoke the existing graph exactly once."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a research question before submitting.")
    if document_count < 1:
        raise NoDocumentsAvailableError("Upload and process at least one PDF first.")
    return workflow.invoke({"question": question.strip()})
