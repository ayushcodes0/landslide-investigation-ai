"""Vector storage for witness-statement embeddings (paper Section 3.1.1).

Uses FAISS (``IndexFlatIP`` over L2-normalised vectors, which makes the inner
product exactly the cosine similarity the paper specifies) and transparently
falls back to a NumPy brute-force index if FAISS is not installed. For corpora
of a few hundred witness chunks both are instantaneous.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.embeddings import l2_normalise

logger = logging.getLogger(__name__)


def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


@dataclass
class SearchHit:
    index: int
    score: float


class VectorStore:
    """Cosine-similarity vector store over witness-statement embeddings."""

    def __init__(self, dimension: int, backend: str = "auto") -> None:
        self.dimension = int(dimension)
        self._vectors: np.ndarray = np.zeros((0, self.dimension), dtype=np.float32)
        self._payloads: list[dict] = []

        if backend == "auto":
            backend = "faiss" if faiss_available() else "numpy"
        self.backend = backend
        self._index = None
        if self.backend == "faiss":
            import faiss

            self._index = faiss.IndexFlatIP(self.dimension)

    # ------------------------------------------------------------------ #
    def add(self, vectors: np.ndarray, payloads: list[dict]) -> None:
        vectors = l2_normalise(np.asarray(vectors, dtype=np.float32))
        if vectors.shape[0] != len(payloads):
            raise ValueError("vectors and payloads length mismatch")
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"expected dimension {self.dimension}, received {vectors.shape[1]}"
            )
        self._vectors = np.vstack([self._vectors, vectors]) if len(self._vectors) else vectors
        self._payloads.extend(payloads)
        if self.backend == "faiss":
            self._index.add(vectors)

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[SearchHit]:
        if len(self._payloads) == 0:
            return []
        k = min(int(top_k), len(self._payloads))
        q = l2_normalise(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))
        if self.backend == "faiss":
            scores, idxs = self._index.search(q, k)
            return [
                SearchHit(index=int(i), score=float(s))
                for s, i in zip(scores[0], idxs[0])
                if i >= 0
            ]
        scores = (self._vectors @ q[0]).astype(float)
        order = np.argsort(-scores)[:k]
        return [SearchHit(index=int(i), score=float(scores[i])) for i in order]

    def score_all(self, query_vector: np.ndarray) -> np.ndarray:
        """Cosine similarity against every stored vector (for the test retriever)."""
        if len(self._payloads) == 0:
            return np.zeros(0, dtype=np.float32)
        q = l2_normalise(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))[0]
        return (self._vectors @ q).astype(np.float32)

    # ------------------------------------------------------------------ #
    @property
    def size(self) -> int:
        return len(self._payloads)

    def payload(self, index: int) -> dict:
        return self._payloads[index]

    @property
    def payloads(self) -> list[dict]:
        return list(self._payloads)

    @property
    def vectors(self) -> np.ndarray:
        return self._vectors

    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(
                {
                    "dimension": self.dimension,
                    "vectors": self._vectors,
                    "payloads": self._payloads,
                },
                fh,
            )

    @classmethod
    def load(cls, path: str | Path, backend: str = "auto") -> "VectorStore":
        with Path(path).open("rb") as fh:
            blob = pickle.load(fh)
        store = cls(blob["dimension"], backend=backend)
        if len(blob["vectors"]):
            store.add(blob["vectors"], blob["payloads"])
        return store
