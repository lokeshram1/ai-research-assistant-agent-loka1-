"""LangGraph tests using mocked search and LLM services."""

from uuid import uuid4

import pytest

from app.agent.rag_graph import build_rag_graph
from app.schemas.chunk import TextChunk
from app.schemas.search import SearchResponse, SearchResult
from app.services.rag_service import NO_INFORMATION_ANSWER, RAGService


class FakeSearchService:
    def __init__(self, results=None, error: Exception | None = None) -> None:
        self.results = results or []
        self.error = error
        self.calls: list[tuple[str, int | None]] = []

    def search(self, query: str, top_k: int | None = None) -> SearchResponse:
        self.calls.append((query, top_k))
        if self.error is not None:
            raise self.error
        return SearchResponse(query=query, results=self.results)


class FakeLLMService:
    def __init__(self, answer: str = "Grounded answer.", error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[tuple[str, str | None]] = []

    def generate_response(self, prompt: str, instructions: str | None = None) -> str:
        self.calls.append((prompt, instructions))
        if self.error is not None:
            raise self.error
        return self.answer


def make_result() -> SearchResult:
    chunk = TextChunk(
        chunk_id=uuid4(),
        filename="graph-source.pdf",
        page_number=6,
        chunk_index=2,
        text="The source reports a 12 percent improvement.",
        token_count=12,
    )
    return SearchResult(chunk=chunk, distance=0.2)


def make_graph(results=None, search_error=None, llm_error=None, top_k=4):
    search = FakeSearchService(results, search_error)
    llm = FakeLLMService(error=llm_error)
    rag = RAGService(search_service=search, llm_service=llm, top_k=top_k)
    return build_rag_graph(rag), search, llm


def test_graph_retrieves_and_generates_grounded_answer() -> None:
    graph, search, llm = make_graph([make_result()])

    state = graph.invoke({"question": "What improvement was reported?"})

    assert state["answer"] == "Grounded answer."
    assert state["verification"].status == "verified"
    assert len(state["results"]) == 1
    assert search.calls == [("What improvement was reported?", 4)]
    assert len(llm.calls) == 1
    assert "The source reports a 12 percent improvement." in llm.calls[0][0]


def test_no_results_route_returns_fallback_without_calling_llm() -> None:
    graph, search, llm = make_graph()

    state = graph.invoke({"question": "Question with no matching documents"})

    assert state["answer"] == NO_INFORMATION_ANSWER
    assert state["sources"] == []
    assert state["verification"].status == "not_applicable"
    assert search.calls == [("Question with no matching documents", 4)]
    assert llm.calls == []


def test_graph_preserves_rag_source_references() -> None:
    graph, _, _ = make_graph([make_result()])

    state = graph.invoke({"question": "What was reported?"})

    assert len(state["sources"]) == 1
    source = state["sources"][0]
    assert source.filename == "graph-source.pdf"
    assert source.page_number == 6
    assert source.chunk_indices == [2]


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_graph_rejects_empty_questions(question: str) -> None:
    graph, search, llm = make_graph([make_result()])

    with pytest.raises(ValueError, match="question"):
        graph.invoke({"question": question})
    assert search.calls == []
    assert llm.calls == []


@pytest.mark.parametrize("initial_state", [{}, {"question": None}, {"question": 42}])
def test_graph_rejects_missing_or_non_string_questions(initial_state) -> None:
    graph, search, llm = make_graph([make_result()])

    with pytest.raises(ValueError, match="question"):
        graph.invoke(initial_state)
    assert search.calls == []
    assert llm.calls == []


def test_graph_propagates_search_errors() -> None:
    graph, _, llm = make_graph(search_error=RuntimeError("search failed"))

    with pytest.raises(RuntimeError, match="search failed"):
        graph.invoke({"question": "Question"})
    assert llm.calls == []


def test_graph_propagates_llm_errors() -> None:
    graph, _, _ = make_graph([make_result()], llm_error=RuntimeError("generation failed"))

    with pytest.raises(RuntimeError, match="generation failed"):
        graph.invoke({"question": "Question"})


def test_graph_top_k_can_be_overridden_at_construction() -> None:
    graph, search, _ = make_graph([make_result()], top_k=4)
    # Rebuild with an explicit graph-level limit; this does not replace the RAG services.
    graph = build_rag_graph(rag_service=RAGService(search, FakeLLMService(), top_k=4), top_k=2)

    graph.invoke({"question": "Question"})

    assert search.calls == [("Question", 2)]


def test_graph_uses_standalone_followup_query_but_keeps_original_question_for_answer() -> None:
    graph, search, llm = make_graph([make_result()])
    question = "What about its limitations?"
    history = [
        {"role": "user", "content": "What benefits did the trial report?"},
        {"role": "assistant", "content": "The trial reported improved outcomes."},
    ]

    state = graph.invoke({"question": question, "conversation_history": history})

    assert search.calls[0][0] != question
    assert "Prior question: What benefits did the trial report?" in search.calls[0][0]
    assert state["question"] == question
    assert f"Current question:\n{question}" in llm.calls[0][0]
    assert state["retrieval_query"] == search.calls[0][0]
