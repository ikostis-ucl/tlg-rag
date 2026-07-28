from __future__ import annotations

from types import SimpleNamespace

import numpy as np


class _IndexFlatIPCompat:
    """Compatibility wrapper that exposes the high-level add/search API."""

    def __init__(self, dim: int) -> None:
        from faiss import swigfaiss_avx2 as swig_faiss

        self._swig_faiss = swig_faiss
        self._dim = int(dim)
        self._index = swig_faiss.IndexFlatIP(self._dim)

    def add(self, vectors: np.ndarray) -> None:
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self._dim:
            raise ValueError(f"Expected vectors with dimension {self._dim}, got {arr.shape[1]}")
        self._index.add(arr.shape[0], self._swig_faiss.swig_ptr(arr))

    def search(self, queries: np.ndarray, k: int):
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self._dim:
            raise ValueError(f"Expected queries with dimension {self._dim}, got {q.shape[1]}")

        top_k = max(int(k), 1)
        distances = np.empty((q.shape[0], top_k), dtype=np.float32)
        indices = np.empty((q.shape[0], top_k), dtype=np.int64)
        self._index.search(
            q.shape[0],
            self._swig_faiss.swig_ptr(q),
            top_k,
            self._swig_faiss.swig_ptr(distances),
            self._swig_faiss.swig_ptr(indices),
        )
        return distances, indices


def _build_faiss_namespace():
    import faiss as upstream_faiss

    if hasattr(upstream_faiss, "IndexFlatIP"):
        return upstream_faiss

    # Fallback for environments where top-level wrappers are incomplete but
    # compiled swig bindings are present.
    return SimpleNamespace(IndexFlatIP=_IndexFlatIPCompat)


faiss = _build_faiss_namespace()


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2-D float32 array along axis=1 (prerequisite for cosine similarity via IndexFlatIP)."""
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (vectors / norms).astype(np.float32)
