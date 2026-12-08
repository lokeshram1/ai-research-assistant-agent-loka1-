"""RAG orchestration tests using mocked search and language-model services."""

from uuid import uuid4

import pytest

from app.schemas.chunk import TextChunk
from app.schemas.rag import RAGResponse
from app.schemas.search import SearchResponse, SearchResult
from app.services.context_builder import ContextBuilder
from app.services.llm_service import EmptyModelResponseError, LLMAPIError
from app.services.rag_service import (
    DEFAULT_TOP_K,
    NO_INFORMATION_ANSWER,
    RAG_SYSTEM_INSTRUCTIONS,
    RAGService,
)


class FakeSearchService:
    """Capture query/limit and return or raise a configured result."""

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
    """Capture the exact prompt and grounding instructions sent for generation."""

    def __init__(self, answer: str = "Generated answer.", error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[tuple[str, str | None]] = []

    def generate_response(self, prompt: str, instructions: str | None = None) -> str:
        self.calls.append((prompt, instructions))
        if self.error is not None:
            raise self.error
        return self.answer


def make_result(
    filename: str = "paper.pdf",
    page_number: int = 3,
    chunk_index: int = 0,
    text: str = "The study found a measurable improvement.",
) -> SearchResult:
    chunk = TextChunk(
        chunk_id=uuid4(),
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        token_count=max(1, len(text) // 4),
    )
    return SearchResult(chunk=chunk, distance=0.25)


def test_successful_rag_retrieves_context_and_generates_answer() -> None:
    result = make_result()
    search = FakeSearchService([result])
    llm = FakeLLMService("The study reported a measurable improvement.")
    service = RAGService(search, llm)

    response = service.answer("What did the study find?")

    assert isinstance(response, RAGResponse)
    assert response.question == "What did the study find?"
    assert response.answer == "The study reported a measurable improvement."
    assert response.verification is not None
    assert response.verification.status == "verified"
    assert search.calls == [("What did the study find?", DEFAULT_TOP_K)]
    assert "What did the study find?" in llm.calls[0][0]
    assert result.chunk.text in llm.calls[0][0]


def test_passage_context_includes_source_metadata_and_original_text() -> None:
    source_text = "Exact source wording remains intact.\nSecond line."
    result = make_result("methods.pdf", 12, 4, source_text)
    search = FakeSearchService([result])
    llm = FakeLLMService()

    RAGService(search, llm).answer("Summarize the passage.")
    prompt = llm.calls[0][0]

    assert "Filename: methods.pdf" in prompt
    assert "Page: 12" in prompt
    assert "Chunk index: 4" in prompt
    assert source_text in prompt


def test_top_k_can_be_configured_and_overridden() -> None:
    search = FakeSearchService([make_result()])
    service = RAGService(search, FakeLLMService(), top_k=3)

    service.answer("Question")
    service.answer("Another question", top_k=2)

    assert search.calls == [("Question", 3), ("Another question", 2)]


def test_source_filename_and_page_are_returned() -> None:
    search = FakeSearchService([make_result("source.pdf", 9, 6)])

    response = RAGService(search, FakeLLMService()).answer("Question")

    assert len(response.sources) == 1
    assert response.sources[0].filename == "source.pdf"
    assert response.sources[0].page_number == 9
    assert response.sources[0].chunk_indices == [6]


def test_retrieved_chunks_from_same_page_share_one_source_reference() -> None:
    results = [
        make_result("same.pdf", 2, 7, "First passage."),
        make_result("same.pdf", 2, 8, "Second passage."),
        make_result("same.pdf", 2, 7, "Repeated chunk."),
        make_result("same.pdf", 3, 1, "A different page."),
    ]
    response = RAGService(FakeSearchService(results), FakeLLMService()).answer("Question")

    assert [(source.filename, source.page_number, source.chunk_indices) for source in response.sources] == [
        ("same.pdf", 2, [7, 8]),
        ("same.pdf", 3, [1]),
    ]


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_empty_question_is_rejected_before_search(question: str) -> None:
    search = FakeSearchService([make_result()])
    llm = FakeLLMService()

    with pytest.raises(ValueError, match="question"):
        RAGService(search, llm).answer(question)
    assert search.calls == []
    assert llm.calls == []


def test_no_documents_or_no_search_matches_returns_without_openai_call() -> None:
    llm = FakeLLMService()
    response = RAGService(FakeSearchService(), llm).answer("Question")

    assert response.answer == NO_INFORMATION_ANSWER
    assert response.sources == []
    assert response.verification is not None
    assert response.verification.status == "not_applicable"
    assert llm.calls == []


def test_search_service_errors_are_propagated() -> None:
    search = FakeSearchService(error=RuntimeError("search unavailable"))
    llm = FakeLLMService()

    with pytest.raises(RuntimeError, match="search unavailable"):
        RAGService(search, llm).answer("Question")
    assert llm.calls == []


def test_llm_service_errors_are_propagated() -> None:
    search = FakeSearchService([make_result()])
    llm = FakeLLMService(error=LLMAPIError("provider unavailable"))

    with pytest.raises(LLMAPIError, match="provider unavailable"):
        RAGService(search, llm).answer("Question")


def test_empty_model_response_is_rejected() -> None:
    search = FakeSearchService([make_result()])
    llm = FakeLLMService(" \n")

    with pytest.raises(EmptyModelResponseError):
        RAGService(search, llm).answer("Question")


def test_grounding_instructions_are_sent_to_llm() -> None:
    llm = FakeLLMService()

    RAGService(FakeSearchService([make_result()]), llm).answer("Question")

    instructions = llm.calls[0][1]
    assert instructions == RAG_SYSTEM_INSTRUCTIONS
    assert "using only" in instructions
    assert "Never invent facts" in instructions
    assert "insufficient" in instructions


def test_followup_history_is_context_only_and_original_question_is_preserved() -> None:
    result = make_result(text="The trial reported mild adverse effects.")
    llm = FakeLLMService("There were mild adverse effects.")
    history = [
        {"role": "user", "content": "Summarize the trial results."},
        {"role": "assistant", "content": "It reported reduced symptoms."},
    ]

    response = RAGService(FakeSearchService([result]), llm).answer_from_results(
        "What about its limitations?", [result], history
    )

    assert response.question == "What about its limitations?"
    assert "Current question:\nWhat about its limitations?" in llm.calls[0][0]
    assert "Recent conversation (for interpreting the question only)" in llm.calls[0][0]
    assert "It reported reduced symptoms." in llm.calls[0][0]
    assert result.chunk.text in llm.calls[0][0]


def test_context_builder_handles_empty_search_results() -> None:
    assert ContextBuilder().build_context([]) == ""
