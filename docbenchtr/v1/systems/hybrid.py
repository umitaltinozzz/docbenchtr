"""Hybrid systems (registry IDs 5, 6, 7)."""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Callable, Mapping, Sequence

from ..chunking.fusion import rrf_fuse
from ..chunking.structure import ChunkUnit
from ..protocol import MAX_RERANK_CANDIDATES, MAX_RANKED_PAGES, RRF_K
from .base import InvalidRankingError, RetrievalRequest, SystemResult
from .classical import BM25Index, BM25System, DenseSystem, HybridRRFSystem


def hybrid_candidate_pool(
    bm25_pages: Sequence[int],
    dense_pages: Sequence[int],
    *,
    max_candidates: int = MAX_RERANK_CANDIDATES,
    rrf_k: int = RRF_K,
) -> list[int]:
    """Deterministic first-20 unique page pool for rerankers (RRF order)."""
    fused, _ = rrf_fuse([list(bm25_pages), list(dense_pages)], k=rrf_k)
    pool: list[int] = []
    seen: set[int] = set()
    for page, _score in fused:
        page = int(page)
        if page in seen:
            continue
        seen.add(page)
        pool.append(page)
        if len(pool) >= max_candidates:
            break
    return pool


class HybridLLMRerankSystem:
    """Hybrid RRF + listwise LLM rerank over the first 20 unique pages (system 6).

    ``rank_fn(query, candidate_pages)`` receives the ordered candidate pool and
    must return a permutation/subset of those pages.  No LLM client is bundled:
    without an injected callable the system reports ``not_run`` explicitly
    (never a fabricated ranking).
    """

    def __init__(
        self,
        bm25: BM25System,
        dense: DenseSystem,
        *,
        rank_fn: Callable[[str, list[int]], Sequence[int]] | None = None,
        max_candidates: int = MAX_RERANK_CANDIDATES,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.rank_fn = rank_fn
        self.max_candidates = max_candidates

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if request.document_id not in self.dense.stores:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        if self.rank_fn is None:
            return SystemResult(
                status="not_run",
                error_reason="llm_reranker_not_configured",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )
        bm25_pages = self.bm25.index.rank(request.document_id, request.query)
        dense_pages = [page for page, _ in self.dense.rank_pages(request)]
        pool = hybrid_candidate_pool(bm25_pages, dense_pages, max_candidates=self.max_candidates)
        ranked_raw = list(self.rank_fn(request.query, list(pool)))
        allowed = set(pool)
        cleaned: list[int] = []
        for raw in ranked_raw:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise InvalidRankingError("invalid_page_type")
            if raw not in allowed:
                raise InvalidRankingError(f"page_not_in_candidate_pool:{raw}")
            if raw not in cleaned:
                cleaned.append(raw)
        return SystemResult(
            final_ranked_pages=cleaned[:MAX_RANKED_PAGES],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{"kind": "hybrid_rerank", "candidate_pool": pool, "returned": cleaned[:MAX_RANKED_PAGES]}],
            extra={"candidate_pool": pool},
        )


class ContextualRetrievalSystem:
    """Hybrid retrieval over contextualized page/chunk texts (system 7).

    ``context_fn(document_id, page_number, text)`` supplies the contextual
    prefix for each page and chunk before BM25 and Dense indexing.  Without a
    context provider the system reports ``not_run`` explicitly.
    """

    def __init__(
        self,
        pages_by_document: Mapping[str, Mapping[int, str]],
        chunks_by_document: Mapping[str, Sequence[ChunkUnit]],
        embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]],
        *,
        context_fn: Callable[[str, int, str], str] | None = None,
    ) -> None:
        self.pages_by_document = pages_by_document
        self.chunks_by_document = chunks_by_document
        self.embed_fn = embed_fn
        self.context_fn = context_fn
        self._hybrid: HybridRRFSystem | None = None
        if context_fn is not None:
            contextual_pages: dict[str, dict[int, str]] = {}
            for document_id, pages in pages_by_document.items():
                contextual_pages[document_id] = {
                    int(page): f"{context_fn(document_id, int(page), text)}\n{text}"
                    for page, text in pages.items()
                }
            contextual_chunks: dict[str, list[ChunkUnit]] = {}
            for document_id, chunks in chunks_by_document.items():
                enriched: list[ChunkUnit] = []
                for chunk in chunks:
                    prefix = context_fn(document_id, chunk.page_number, chunk.text)
                    enriched.append(replace(chunk, text=f"{prefix}\n{chunk.text}"))
                contextual_chunks[document_id] = enriched
            self._hybrid = HybridRRFSystem(
                BM25System(contextual_pages),
                DenseSystem(contextual_chunks, embed_fn),
            )

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        if self._hybrid is None:
            return SystemResult(status="not_run", error_reason="context_provider_not_configured")
        result = self._hybrid.retrieve(request)
        result.retrieval_trace.append({"kind": "contextual_retrieval", "context_provider": "injected"})
        return result


__all__ = [
    "BM25Index",
    "ContextualRetrievalSystem",
    "HybridLLMRerankSystem",
    "HybridRRFSystem",
    "hybrid_candidate_pool",
]
