"""Deterministic validation of RAG source references against retrieved chunks."""

from collections import defaultdict
from collections.abc import Sequence

from app.schemas.rag import CitationVerificationResult, InvalidCitation, SourceReference
from app.schemas.search import SearchResult


class CitationVerificationService:
    """Check citations against source metadata without making model calls."""

    def verify(
        self,
        answer: str,
        citations: Sequence[SourceReference],
        retrieved_results: Sequence[SearchResult],
        *,
        insufficient_information: bool = False,
    ) -> CitationVerificationResult:
        """Validate each citation and report unsupported or omitted references.

        This checks source-reference metadata only. It does not establish that
        the answer's factual claims are supported by the cited passage text.
        """
        if insufficient_information:
            return CitationVerificationResult(
                status="not_applicable",
                explanation="The answer indicates that the retrieved information was insufficient.",
            )

        expected: dict[tuple[str, int], set[int]] = defaultdict(set)
        for result in retrieved_results:
            chunk = result.chunk
            expected[(chunk.filename, chunk.page_number)].add(chunk.chunk_index)
        retrieved_filenames = {filename for filename, _ in expected}

        valid: list[SourceReference] = []
        invalid: list[InvalidCitation] = []
        covered: dict[tuple[str, int], set[int]] = defaultdict(set)
        seen: set[tuple[str, int, tuple[int, ...]]] = set()

        for citation in citations:
            key = (citation.filename, citation.page_number)
            citation_identity = (
                citation.filename,
                citation.page_number,
                tuple(sorted(citation.chunk_indices)),
            )

            reason: str | None = None
            if citation_identity in seen:
                reason = "Duplicate citation reference."
            elif citation.filename not in retrieved_filenames:
                reason = "Filename was not present in the retrieved document chunks."
            elif key not in expected:
                reason = "Page number was not retrieved for this filename."
            elif len(set(citation.chunk_indices)) != len(citation.chunk_indices):
                reason = "Citation contains duplicate chunk indices."
            elif not set(citation.chunk_indices).issubset(expected[key]):
                reason = "One or more chunk indices were not retrieved for this filename and page."

            seen.add(citation_identity)
            if reason is not None:
                invalid.append(InvalidCitation(citation=citation, reason=reason))
                continue

            valid.append(citation)
            covered[key].update(citation.chunk_indices)

        missing: list[SourceReference] = []
        for (filename, page_number), chunk_indices in expected.items():
            omitted_indices = sorted(chunk_indices - covered[(filename, page_number)])
            if omitted_indices:
                missing.append(
                    SourceReference(
                        filename=filename,
                        page_number=page_number,
                        chunk_indices=omitted_indices,
                    )
                )

        if invalid:
            status = "failed"
            explanation = "One or more citations do not match retrieved source metadata."
            if missing:
                explanation += " Some retrieved source references are also missing."
        elif missing or (answer.strip() and not citations):
            status = "missing"
            explanation = "The answer has omitted one or more source references available from retrieval."
            if not expected:
                explanation = "The answer has no citations and no retrieved source metadata is available."
        else:
            status = "verified"
            explanation = "All supplied citations match retrieved source metadata."

        return CitationVerificationResult(
            status=status,
            valid_citations=valid,
            invalid_citations=invalid,
            missing_citations=missing,
            explanation=explanation,
        )
