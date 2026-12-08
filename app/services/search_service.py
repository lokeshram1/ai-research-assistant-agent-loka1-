"""Natural-language semantic search over the existing ChromaDB collection."""

from app.schemas.search import SearchResponse
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore

DEFAULT_TOP_K = 5


class SearchService:
    """Coordinate query embedding with retrieval from the existing vector store."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()
        self.top_k = top_k

    def search(self, query: str, top_k: int | None = None) -> SearchResponse:
        """Return the closest stored chunks for a non-empty natural-language query."""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be empty or whitespace-only.")

        result_limit = self.top_k if top_k is None else top_k
        if result_limit < 1:
            raise ValueError("top_k must be at least 1.")

        if self.vector_store.count() == 0:
            return SearchResponse(query=normalized_query, results=[])

        query_embedding = self.embedding_service.embed_query(normalized_query)
        results = self.vector_store.query_by_embedding(query_embedding, top_k=result_limit)
        return SearchResponse(query=normalized_query, results=results)
