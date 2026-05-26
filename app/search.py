from __future__ import annotations

import logging

from app.embeddings import EmbeddingService
from app.faiss_store import FaissVectorStore

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(self, embedding_service: EmbeddingService, vector_store: FaissVectorStore) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search(self, query: str, top_k: int) -> list[dict]:
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be empty")
        logger.info("Running semantic search", extra={"top_k": top_k})
        query_embedding = self.embedding_service.encode_query(normalized_query)
        return self.vector_store.search(query_embedding, top_k)
