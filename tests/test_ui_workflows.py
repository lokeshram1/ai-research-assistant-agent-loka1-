"""Tests for question workflow validation and answer presentation data."""

import pytest

from app.schemas.rag import CitationVerificationResult, SourceReference
from app.ui.presentation import build_answer_display
from app.ui.workflows import (
    NoDocumentsAvailableError,
    clear_api_key,
    clear_chat_history,
    submit_question,
)


class FakeGraph:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result or {"answer": "Grounded response.", "sources": [], "verification": None}
        self.error = error
        self.calls = []

    def invoke(self, state):
        self.calls.append(state)
        if self.error:
            raise self.error
        return self.result


def test_question_submission_invokes_graph_and_normalizes_question() -> None:
    graph = FakeGraph()

    result = submit_question("  What did the paper find?  ", 3, graph)

    assert result["answer"] == "Grounded response."
    assert graph.calls == [{"question": "What did the paper find?", "conversation_history": []}]


def test_question_submission_passes_history_for_followups() -> None:
    graph = FakeGraph()
    history = [
        {"role": "user", "content": "Summarize this study."},
        {"role": "assistant", "content": "It studied a new treatment."},
    ]

    submit_question("What about the limitations?", 2, graph, history)

    assert graph.calls[0]["question"] == "What about the limitations?"
    assert graph.calls[0]["conversation_history"] == history


def test_clear_chat_removes_only_chat_transcript() -> None:
    state = {"chat_messages": [{"role": "user", "content": "Question"}], "openai_key_input": "key"}

    clear_chat_history(state)

    assert state["chat_messages"] == []
    assert state["openai_key_input"] == "key"


def test_clear_api_key_clears_session_widget_and_connection_status() -> None:
    state = {"openai_key_input": "session-secret", "connection_status": (True, "Connected")}

    clear_api_key(state)

    assert state["openai_key_input"] == ""
    assert "connection_status" not in state


@pytest.mark.parametrize("question", ["", "  ", "\n"])
def test_empty_question_is_rejected_without_graph_call(question: str) -> None:
    graph = FakeGraph()

    with pytest.raises(ValueError, match="question"):
        submit_question(question, 1, graph)
    assert graph.calls == []


def test_question_without_uploaded_documents_is_rejected() -> None:
    graph = FakeGraph()

    with pytest.raises(NoDocumentsAvailableError, match="Upload"):
        submit_question("Question", 0, graph)
    assert graph.calls == []


def test_graph_errors_propagate_for_safe_ui_handling() -> None:
    graph = FakeGraph(error=RuntimeError("graph failed"))

    with pytest.raises(RuntimeError, match="graph failed"):
        submit_question("Question", 1, graph)


def test_answer_display_preserves_sources_and_citation_verification() -> None:
    source = SourceReference(filename="paper.pdf", page_number=8, chunk_indices=[1, 3])
    verification = CitationVerificationResult(
        status="failed",
        valid_citations=[],
        invalid_citations=[],
        missing_citations=[source],
        explanation="One source was omitted.",
    )

    displayed = build_answer_display(
        {"answer": "The result was positive.", "sources": [source], "verification": verification}
    )

    assert displayed == {
        "answer": "The result was positive.",
        "sources": [{"filename": "paper.pdf", "page_number": 8, "chunk_indices": [1, 3]}],
        "verification": verification.model_dump(),
    }
