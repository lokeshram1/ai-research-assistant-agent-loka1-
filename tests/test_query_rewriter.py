"""Tests for bounded, deterministic follow-up retrieval query construction."""

from app.services.query_rewriter import build_standalone_retrieval_query


def test_self_contained_question_is_not_changed_by_history() -> None:
    history = [{"role": "user", "content": "Summarize the paper."}]
    question = "Which participants were enrolled in the randomized trial?"

    assert build_standalone_retrieval_query(question, history) == question


def test_ambiguous_followup_uses_only_latest_exchange() -> None:
    history = [
        {"role": "user", "content": "An older unrelated question."},
        {"role": "assistant", "content": "An old answer."},
        {"role": "user", "content": "What does the new trial report?"},
        {"role": "assistant", "content": "It reports reduced symptoms in adolescents."},
    ]

    query = build_standalone_retrieval_query("What about its limitations?", history)

    assert "Prior question: What does the new trial report?" in query
    assert "Prior answer context: It reports reduced symptoms in adolescents." in query
    assert "older unrelated" not in query
    assert "Follow-up question: What about its limitations?" in query


def test_unresolvable_followup_without_context_stays_unchanged() -> None:
    assert build_standalone_retrieval_query("What about those?", []) == "What about those?"


def test_previous_exchange_context_is_bounded() -> None:
    history = [
        {"role": "user", "content": "A" * 1000},
        {"role": "assistant", "content": "B" * 2000},
    ]

    query = build_standalone_retrieval_query("What about it?", history)

    assert len(query) < 900
