"""Format retrieved search matches as source-labelled model context."""

from collections.abc import Sequence

from app.schemas.search import SearchResult


class ContextBuilder:
    """Build a context string without rewriting retrieved passage text."""

    def build_context(self, results: Sequence[SearchResult]) -> str:
        """Format each result with its filename, page, chunk index, and exact text."""
        sections = []
        for passage_number, result in enumerate(results, start=1):
            chunk = result.chunk
            sections.append(
                f"[Passage {passage_number}]\n"
                f"Filename: {chunk.filename}\n"
                f"Page: {chunk.page_number}\n"
                f"Chunk index: {chunk.chunk_index}\n"
                f"Text:\n{chunk.text}"
            )
        return "\n\n".join(sections)
