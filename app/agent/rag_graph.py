"""LangGraph orchestration for the existing source-grounded RAG workflow."""

from collections.abc import Mapping
from typing import NotRequired, Required, TypedDict

from langgraph.graph import END, StateGraph

from app.schemas.rag import CitationVerificationResult, SourceReference
from app.schemas.search import SearchResult
from app.services.query_rewriter import build_standalone_retrieval_query
from app.services.rag_service import DEFAULT_TOP_K, RAGService


class RAGGraphState(TypedDict):
    """Question, retrieved passages, generated answer, and source references."""

    question: Required[str]
    results: NotRequired[list[SearchResult]]
    conversation_history: NotRequired[list[dict[str, str]]]
    retrieval_query: NotRequired[str]
    answer: NotRequired[str]
    sources: NotRequired[list[SourceReference]]
    verification: NotRequired[CitationVerificationResult]


def build_rag_graph(
    rag_service: RAGService | None = None,
    top_k: int | None = None,
):
    """Build and compile a reusable retrieval/conditional-answer workflow."""
    service = rag_service if rag_service is not None else RAGService()
    result_limit = service.top_k if top_k is None else top_k
    if isinstance(result_limit, bool) or not isinstance(result_limit, int) or result_limit < 1:
        raise ValueError("top_k must be a positive integer.")

    def retrieve(state: RAGGraphState) -> dict[str, object]:
        question = state.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty or whitespace-only.")
        normalized_question = question.strip()
        history: list[Mapping[str, str]] = state.get("conversation_history", [])
        retrieval_query = state.get("retrieval_query") or build_standalone_retrieval_query(
            normalized_question,
            history,
        )
        search_response = service.search_service.search(retrieval_query, top_k=result_limit)
        return {
            "question": normalized_question,
            "retrieval_query": retrieval_query,
            "results": search_response.results,
        }

    def route_after_retrieval(state: RAGGraphState) -> str:
        return "generate_answer" if state.get("results") else "no_results"

    def generate_answer(state: RAGGraphState) -> dict[str, object]:
        response = service.answer_from_results(
            state["question"],
            state["results"],
            state.get("conversation_history", []),
        )
        return {
            "answer": response.answer,
            "sources": response.sources,
            "verification": response.verification,
        }

    def return_no_results(state: RAGGraphState) -> dict[str, object]:
        response = service.answer_from_results(
            state["question"], [], state.get("conversation_history", [])
        )
        return {
            "answer": response.answer,
            "sources": response.sources,
            "verification": response.verification,
        }

    graph = StateGraph(RAGGraphState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("no_results", return_no_results)
    graph.set_entry_point("retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {"generate_answer": "generate_answer", "no_results": "no_results"},
    )
    graph.add_edge("generate_answer", END)
    graph.add_edge("no_results", END)
    return graph.compile()
