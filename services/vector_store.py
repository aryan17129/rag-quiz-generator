"""Local persistent ChromaDB vector storage and similarity search service."""

from __future__ import annotations

from pathlib import Path

import chromadb

from config import CHROMA_COLLECTION_NAME, CHROMA_DB_DIR, TOP_K_CHUNKS
from models.quiz_models import DocumentChunk, RetrievedChunk


class VectorStoreService:
    """Manages persistent chunk embeddings and metadata in local ChromaDB."""

    def __init__(
        self,
        persist_directory: Path | str = CHROMA_DB_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_document(
        self,
        document_id: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Replace any existing chunks for document_id and store fresh embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match.")

        existing = self._collection.get(
            where={"document_id": document_id},
            include=[],
        )
        existing_ids = existing.get("ids") or []
        if existing_ids:
            self._collection.delete(ids=existing_ids)

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embeddings = embeddings[start : start + batch_size]
            self._collection.add(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.text for c in batch_chunks],
                embeddings=batch_embeddings,
                metadatas=[
                    {
                        "document_id": c.document_id,
                        "document_name": c.document_name,
                        "page_number": c.page_number,
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch_chunks
                ],
            )

        return len(chunks)

    def count_document_chunks(self, document_id: str) -> int:
        """Return the number of stored chunks belonging to document_id."""
        result = self._collection.get(
            where={"document_id": document_id},
            include=[],
        )
        return len(result.get("ids") or [])

    def query_similar(
        self,
        query_embedding: list[float],
        document_id: str,
        top_k: int = TOP_K_CHUNKS,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k semantically similar chunks scoped to document_id."""
        available = self.count_document_chunks(document_id)
        if available == 0:
            return []

        n_results = min(top_k, available)
        response = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where={"document_id": document_id},
            include=["documents", "metadatas", "distances"],
        )

        ids = (response.get("ids") or [[]])[0]
        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=doc_text,
                    document_id=str(meta["document_id"]),
                    document_name=str(meta["document_name"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    distance=float(dist),
                )
            )
        return retrieved
