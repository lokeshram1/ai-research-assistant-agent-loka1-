"""Small UI workflow adapters around the existing LangGraph workflow."""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol


class GraphWorkflow(Protocol):
    """The invocation interface exposed by the compiled LangGraph workflow."""

    def invoke(self, state: dict[str, Any]) -> dict[str, Any]: ...


class NoDocumentsAvailableError(ValueError):
    """Raised when a question is submitted before any chunks are stored."""


def build_request_workflow(session_key: str | None, selected_model: str | None) -> GraphWorkflow:
    """Build an uncached graph with a request-scoped OpenAI client."""
    from app.agent.rag_graph import build_rag_graph
    from app.services.openai_configuration import create_request_llm_service
    from app.services.rag_service import RAGService

    rag_service = RAGService(llm_service=create_request_llm_service(session_key, selected_model))
    return build_rag_graph(rag_service=rag_service)


def submit_question(
    question: str,
    document_count: int,
    workflow: GraphWorkflow,
    conversation_history: Sequence[Mapping[str, str]] = (),
) -> dict[str, Any]:
    """Validate input and invoke the graph with original question and prior turns."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a research question before submitting.")
    if document_count < 1:
        raise NoDocumentsAvailableError("Upload and process at least one PDF first.")
    return workflow.invoke(
        {
            "question": question.strip(),
            "conversation_history": [dict(message) for message in conversation_history],
        }
    )


def clear_chat_history(session_state: Any) -> None:
    """Remove chat transcript and pending answer data from Streamlit session state."""
    session_state["chat_messages"] = []


def clear_api_key(session_state: Any) -> None:
    """Clear the active-session key widget and cached connection message."""
    session_state["openai_key_input"] = ""
    session_state.pop("connection_status", None)
