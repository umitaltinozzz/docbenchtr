"""Exact NumPy vector store used as the reference engine (Ö23)."""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms == 0, 1.0, norms)
    return matrix / safe


def cosine_search(
    query: np.ndarray,
    vectors: np.ndarray,
    ids: Sequence[str],
    *,
    k: int = 10,
    mask: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    """Exact cosine search; deterministic tie break by id ascending."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors length mismatch")
    if vectors.size == 0:
        return []
    q = np.asarray(query, dtype=float)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        scores = np.zeros(len(ids), dtype=float)
    else:
        mat = _normalize(np.asarray(vectors, dtype=float))
        scores = mat @ (q / q_norm)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    order = sorted(
        range(len(ids)),
        key=lambda i: (-float(scores[i]), str(ids[i])),
    )
    results = []
    for index in order:
        if mask is not None and not bool(mask[index]):
            continue
        if not np.isfinite(scores[index]):
            continue
        results.append((str(ids[index]), float(scores[index])))
        if len(results) >= k:
            break
    return results


class NumpyExactStore:
    """In-memory exact cosine store; the v1 base store."""

    backend = "numpy_exact"
    exact = True

    def __init__(self, dimension: int) -> None:
        self.dimension = int(dimension)
        self._ids: list[str] = []
        self._vectors: list[list[float]] = []
        self._metadata: list[dict[str, Any]] = []
        self._index: dict[str, int] = {}
        self._matrix: np.ndarray | None = None
        self._normalized: np.ndarray | None = None
        self._id_rank: np.ndarray | None = None

    def add(
        self,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        metadata: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        metadata = metadata or [{} for _ in ids]
        if not (len(ids) == len(vectors) == len(metadata)):
            raise ValueError("ids, vectors and metadata must have equal length")
        for item_id, vector, meta in zip(ids, vectors, metadata):
            values = [float(x) for x in vector]
            if len(values) != self.dimension:
                raise ValueError(f"vector for {item_id} has wrong dimension")
            if item_id in self._index:
                position = self._index[item_id]
                self._vectors[position] = values
                self._metadata[position] = dict(meta)
            else:
                self._index[item_id] = len(self._ids)
                self._ids.append(str(item_id))
                self._vectors.append(values)
                self._metadata.append(dict(meta))
        self._matrix = None
        self._normalized = None
        self._id_rank = None

    def finalize(self) -> None:
        """Materialise and row-normalise the matrix once at index close."""
        if self._normalized is not None:
            return
        if not self._ids:
            self._matrix = np.empty((0, self.dimension), dtype=float)
            self._normalized = self._matrix
            self._id_rank = np.empty(0, dtype=np.int64)
            return
        self._matrix = np.asarray(self._vectors, dtype=float)
        self._normalized = _normalize(self._matrix)
        sorted_ids = sorted(range(len(self._ids)), key=lambda i: self._ids[i])
        rank = np.empty(len(self._ids), dtype=np.int64)
        for position, row_index in enumerate(sorted_ids):
            rank[row_index] = position
        self._id_rank = rank

    def search(
        self,
        query: Sequence[float],
        k: int = 10,
        *,
        filter_fn: Callable[[Mapping[str, Any]], bool] | None = None,
    ) -> list[tuple[str, float]]:
        q = np.asarray(query, dtype=float)
        if len(q) != self.dimension:
            raise ValueError("query dimension mismatch")
        if not self._ids:
            return []
        if self._normalized is None:
            self.finalize()
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            scores = np.zeros(len(self._ids), dtype=float)
        else:
            scores = self._normalized @ (q / q_norm)
        if filter_fn is not None:
            mask = np.asarray(
                [bool(filter_fn(meta)) for meta in self._metadata], dtype=bool
            )
            scores = np.where(mask, scores, -np.inf)
        valid = np.flatnonzero(np.isfinite(scores))
        if valid.size == 0:
            return []
        # Preserve the original cosine_search corner behaviour for k <= 0
        # (one best result was returned because the break happened after append).
        limit = max(1, int(k))
        order = valid[np.lexsort((self._id_rank[valid], -scores[valid]))][:limit]
        return [(self._ids[int(i)], float(scores[int(i)])) for i in order]

    def metadata(self, item_id: str) -> dict[str, Any]:
        return dict(self._metadata[self._index[item_id]])

    def __len__(self) -> int:
        return len(self._ids)

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "exact": self.exact,
            "dimension": self.dimension,
            "vector_count": len(self._ids),
            "index_size_bytes": int(np.asarray(self._vectors, dtype=np.float32).nbytes) if self._vectors else 0,
        }


def ann_recall_at_k(
    exact_ids: Sequence[str],
    ann_ids: Sequence[str],
    k: int = 10,
) -> float:
    exact = set(exact_ids[:k])
    ann = set(ann_ids[:k])
    if not exact:
        return 0.0
    return len(exact & ann) / len(exact)


def ann_quality_report(
    query_results: Sequence[tuple[Sequence[str], Sequence[str]]],
    *,
    index_size_bytes: int | None = None,
    cold_latency_ms: Sequence[float] | None = None,
    warm_latency_ms: Sequence[float] | None = None,
    k: int = 10,
) -> dict[str, Any]:
    recalls = [ann_recall_at_k(exact, ann, k=k) for exact, ann in query_results]
    report: dict[str, Any] = {
        "queries": len(recalls),
        "k": k,
        "ann_recall_at_k": sum(recalls) / len(recalls) if recalls else None,
        "per_query_recall": recalls,
        "index_size_bytes": index_size_bytes,
    }
    for label, values in (("cold_latency_ms", cold_latency_ms), ("warm_latency_ms", warm_latency_ms)):
        if values:
            ordered = sorted(float(v) for v in values)
            report[label] = {
                "n": len(ordered),
                "p50": ordered[len(ordered) // 2],
                "p95": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
            }
    return report
