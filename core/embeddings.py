"""Embedding generation with a configurable provider (paper Section 3.1.1).

The paper uses OpenAI's ``text-embedding-3-small`` with cosine similarity.
That is reproduced exactly when an API key is configured. Two local fallbacks
keep the system fully demonstrable offline:

1. ``sentence-transformers`` (all-MiniLM-L6-v2) - a real neural sentence
   encoder, cosine-similarity trained, 384-d.
2. ``tfidf`` - a scikit-learn TF-IDF + SVD projection. Always available, no
   downloads, deterministic. Weakest of the three, used as a last resort.

All providers L2-normalise their output so that an inner product *is* the
cosine similarity, which is what the paper's retrieval step requires.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

import numpy as np

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


def l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows are left as zeros."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query vector against a matrix of vectors."""
    q = l2_normalise(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))[0]
    m = l2_normalise(np.asarray(matrix, dtype=np.float32))
    return m @ q


@dataclass
class EmbeddingInfo:
    provider: str
    model: str
    dimension: int
    detail: str


class BaseEmbedder:
    provider = "base"
    model_name = "base"

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def info(self) -> EmbeddingInfo:  # pragma: no cover - interface
        raise NotImplementedError


class OpenAIEmbedder(BaseEmbedder):
    """Reproduces the paper: OpenAI text-embedding-3-small."""

    provider = "openai"

    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI

        self.settings = settings
        self.model_name = settings.embedding_model
        self._client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url or None,
            timeout=settings.llm_timeout_s,
        )
        self._dim: int | None = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1536), dtype=np.float32)
        vectors: list[list[float]] = []
        batch = 96
        for i in range(0, len(texts), batch):
            resp = self._client.embeddings.create(
                model=self.model_name, input=texts[i : i + batch]
            )
            vectors.extend(d.embedding for d in resp.data)
        arr = l2_normalise(np.array(vectors, dtype=np.float32))
        self._dim = arr.shape[1]
        return arr

    def info(self) -> EmbeddingInfo:
        return EmbeddingInfo(
            provider="openai",
            model=self.model_name,
            dimension=self._dim or 1536,
            detail="OpenAI embeddings API - identical to the model used in the paper.",
        )


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local neural sentence encoder (no API key required)."""

    provider = "sentence-transformers"

    def __init__(self, settings: Settings) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = settings.local_embedding_model
        self._model = SentenceTransformer(self.model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = self._model.encode(
            texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False
        )
        return l2_normalise(np.asarray(vecs, dtype=np.float32))

    def info(self) -> EmbeddingInfo:
        return EmbeddingInfo(
            provider="sentence-transformers",
            model=self.model_name,
            dimension=self._dim,
            detail=(
                "Local sentence-transformer. A genuine neural encoder, but not the "
                "text-embedding-3-small model used in the paper."
            ),
        )


class TfidfEmbedder(BaseEmbedder):
    """Dependency-light deterministic fallback: TF-IDF + truncated SVD."""

    provider = "tfidf"
    model_name = "tfidf+svd"

    def __init__(self, settings: Settings, n_components: int = 256) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self._svd_cls = TruncatedSVD
        self._svd = None
        self._n_components = n_components
        self._fitted = False
        self._dim = n_components

    def fit(self, corpus: list[str]) -> None:
        tfidf = self._vectorizer.fit_transform(corpus)
        n_comp = max(2, min(self._n_components, min(tfidf.shape) - 1))
        self._svd = self._svd_cls(n_components=n_comp, random_state=42)
        self._svd.fit(tfidf)
        self._dim = n_comp
        self._fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        if not self._fitted:
            self.fit(texts)
        mat = self._vectorizer.transform(texts)
        return l2_normalise(np.asarray(self._svd.transform(mat), dtype=np.float32))

    def info(self) -> EmbeddingInfo:
        return EmbeddingInfo(
            provider="tfidf",
            model="TF-IDF (1-2 gram) + TruncatedSVD",
            dimension=self._dim,
            detail=(
                "Deterministic lexical-statistical fallback. Captures far less semantics "
                "than the paper's embedding model; use only when nothing else is available."
            ),
        )


def build_embedder(settings: Settings | None = None, provider: str | None = None) -> BaseEmbedder:
    """Construct an embedder, degrading gracefully if a provider is unavailable."""
    settings = settings or get_settings()
    want = (provider or settings.resolved_embedding_provider()).lower()

    order = [want] + [p for p in ("openai", "sentence-transformers", "tfidf") if p != want]
    last_error: Exception | None = None
    for candidate in order:
        try:
            if candidate == "openai":
                if not settings.llm_available:
                    continue
                return OpenAIEmbedder(settings)
            if candidate == "sentence-transformers":
                return SentenceTransformerEmbedder(settings)
            if candidate == "tfidf":
                return TfidfEmbedder(settings)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("embedding provider %s unavailable: %s", candidate, exc)
    raise RuntimeError(f"No embedding provider could be constructed: {last_error}")


def text_fingerprint(texts: list[str], model: str) -> str:
    """Stable hash of a corpus + model, used for caching embeddings."""
    h = hashlib.sha256(model.encode("utf-8"))
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]
