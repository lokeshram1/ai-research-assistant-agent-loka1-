"""Build concise standalone retrieval queries for ambiguous follow-ups."""

from collections.abc import Mapping, Sequence
import re
from textwrap import shorten

_FOLLOW_UP_REFERENCE = re.compile(
    r"\b(it|they|them|this|that|these|those|their|its|same|also|instead|there|"
    r"what about|how about|the study|the paper|the method|the result|these findings)\b",
    re.IGNORECASE,
)


def build_standalone_retrieval_query(
    question: str,
    conversation_history: Sequence[Mapping[str, str]] = (),
) -> str:
    """Resolve short references from only the latest exchange, when needed.

    Self-contained questions are passed through unchanged. For an ambiguous
    follow-up, the latest user question and a bounded excerpt of the latest
    assistant answer provide context without concatenating the full transcript.
    """
    if not conversation_history:
        return question
    if len(question.split()) > 6 and not _FOLLOW_UP_REFERENCE.search(question):
        return question

    previous_question = next(
        (
            item.get("content", "").strip()
            for item in reversed(conversation_history)
            if item.get("role") == "user" and item.get("content", "").strip()
        ),
        "",
    )
    previous_answer = next(
        (
            item.get("content", "").strip()
            for item in reversed(conversation_history)
            if item.get("role") == "assistant" and item.get("content", "").strip()
        ),
        "",
    )
    if not previous_question and not previous_answer:
        return question

    context_parts = []
    if previous_question:
        context_parts.append(f"Prior question: {shorten(previous_question, width=320)}")
    if previous_answer:
        context_parts.append(f"Prior answer context: {shorten(previous_answer, width=420)}")
    context_parts.append(f"Follow-up question: {question}")
    return "\n".join(context_parts)
