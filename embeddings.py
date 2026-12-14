"""Embedding providers supporting Gemini API with a local SentenceTransformer fallback."""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Protocol

from config import Settings


class EmbeddingBackend(Protocol):
    """Interface for document and query embedding generation."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for corpus chunks."""

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for a user query."""


class LocalEmbeddingBackend:
    """Offline embedding backend powered by SentenceTransformers."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        return vector.tolist()


class GeminiEmbeddingBackend:
    """Google Gemini API embedding backend via google-genai."""

    def __init__(self, api_key: str, model_name: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name

    def embed_documents(self, texts: list[str], batch_size: int = 40) -> list[list[float]]:
        from google.genai import errors, types

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            for attempt in range(5):
                try:
                    response = self._client.models.embed_content(
                        model=self._model_name,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                    )
                    all_vectors.extend(list(item.values) for item in response.embeddings)
                    break
                except errors.ClientError as exc:
                    if exc.code == 429 and attempt < 4:
                        # Respect Gemini free-tier per-minute embedding quota.
                        time.sleep(20 * (attempt + 1))
                        continue
                    raise
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        from google.genai import errors, types

        for attempt in range(4):
            try:
                response = self._client.models.embed_content(
                    model=self._model_name,
                    contents=text,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
                )
                return list(response.embeddings[0].values)
            except errors.ClientError as exc:
                if exc.code == 429 and attempt < 3:
                    time.sleep(15 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("Failed to generate query embedding after retries")


@lru_cache(maxsize=2)
def _cached_local_backend(model_name: str) -> LocalEmbeddingBackend:
    return LocalEmbeddingBackend(model_name)


@lru_cache(maxsize=2)
def _cached_gemini_backend(api_key: str, model_name: str) -> GeminiEmbeddingBackend:
    return GeminiEmbeddingBackend(api_key=api_key, model_name=model_name)


def get_embedding_backend(settings: Settings) -> EmbeddingBackend:
    """Return Gemini embeddings when GEMINI_API_KEY is configured, else local embeddings."""
    if settings.use_gemini and settings.gemini_api_key:
        return _cached_gemini_backend(settings.gemini_api_key, settings.gemini_embedding_model)
    return _cached_local_backend(settings.local_embedding_model)
