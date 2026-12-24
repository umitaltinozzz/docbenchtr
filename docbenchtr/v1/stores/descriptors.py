"""Store/engine descriptors for the seven-axis ablation (Ö22-Ö23)."""
from __future__ import annotations

from typing import Any

from ..protocol import EMBEDDING_MODEL, EMBEDDING_REVISION

STORE_BACKENDS: dict[str, dict[str, Any]] = {
    "numpy_exact": {
        "engine": "numpy",
        "exact": True,
        "distance": "cosine",
        "external_fusion": "rrf_outside_store",
        "same_vectors": True,
    },
    "qdrant_exact": {
        "engine": "qdrant",
        "exact": True,
        "distance": "Cosine",
        "external_fusion": "rrf_outside_store",
        "same_vectors": True,
        "ann": False,
    },
    "qdrant_hnsw": {
        "engine": "qdrant",
        "exact": False,
        "distance": "Cosine",
        "external_fusion": "rrf_outside_store",
        "same_vectors": True,
        "ann": True,
        "note": "Approximate search; report ANN Recall@10, index size, cold/warm latency.",
    },
    "opensearch": {
        "engine": "opensearch",
        "exact": False,
        "distance": "cosinesimil",
        "external_fusion": "rrf_outside_store",
        "same_vectors": True,
        "ann": True,
        "note": "Keep identical vectors and external RRF for BM25 + k-NN.",
    },
}


def store_descriptor(
    backend: str,
    *,
    embedding_model: str = EMBEDDING_MODEL,
    embedding_revision: str = EMBEDDING_REVISION,
    candidate_k: int = 20,
) -> dict[str, Any]:
    if backend not in STORE_BACKENDS:
        raise ValueError(f"Unknown store backend: {backend}")
    return {
        "backend": backend,
        **STORE_BACKENDS[backend],
        "embedding_model": embedding_model,
        "embedding_revision": embedding_revision,
        "candidate_k": candidate_k,
    }
