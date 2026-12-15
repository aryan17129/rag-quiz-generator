"""Semantic retrieval service orchestrating query embedding and ChromaDB search."""

from __future__ import annotations

from config import DEFAULT_RETRIEVAL_QUERY, TOP_K_CHUNKS
from models.quiz_models import RetrievedChunk
from services.embedding_service import EmbeddingService
from services.vector_store import VectorStoreService


class RetrievalService:
    """Retrieves the top semantically relevant chunks for a processed PDF."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve_top_chunks(
        self,
        document_id: str,
        query: str | None = None,
        top_k: int = TOP_K_CHUNKS,
    ) -> list[RetrievedChunk]:
        """Embed the query and fetch top_k matching chunks from ChromaDB."""
        effective_query = (query or "").strip() or DEFAULT_RETRIEVAL_QUERY
        query_embedding = self.embedding_service.embed_query(effective_query)
        return self.vector_store.query_similar(
            query_embedding=query_embedding,
            document_id=document_id,
            top_k=top_k,
        )
