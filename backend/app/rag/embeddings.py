import hashlib
import math
from typing import Protocol

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class DeterministicHashEmbeddings:
    """Lightweight deterministic embeddings for offline unit tests when no API key is set."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.model_name = "deterministic-hash-test"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = text.lower().split()
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class GeminiEmbeddingProvider:
    """Wrapper around Google Gemini embeddings."""

    def __init__(self, api_key: str, model: str) -> None:
        self.model_name = model
        self._client = GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=api_key,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


def is_gemini_embedding_configured() -> bool:
    """Return True if a non-placeholder Gemini embedding API key is configured."""
    return bool(get_settings().effective_embedding_api_key)


def get_embedding_provider() -> EmbeddingProvider:
    """Return Gemini embeddings when configured, otherwise deterministic test embeddings."""
    settings = get_settings()
    api_key = settings.effective_embedding_api_key
    if api_key:
        return GeminiEmbeddingProvider(
            api_key=api_key,
            model=settings.gemini_embedding_model,
        )
    logger.warning("Gemini embedding API key not configured; using deterministic hash embeddings fallback")
    return DeterministicHashEmbeddings()
