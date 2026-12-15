"""Local embedding generation service using Sentence Transformers."""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


class EmbeddingService:
    """Generates normalized vector embeddings locally without paid API calls."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        try:
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of text chunks as normalized float vectors."""
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query as a normalized float vector."""
        vector = self._model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
