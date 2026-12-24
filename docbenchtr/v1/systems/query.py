"""Query-transformed retrieval systems (registry IDs 8 and 9)."""
from __future__ import annotations

import time
from typing import Callable, Sequence

from ..chunking.fusion import rrf_fuse
from ..protocol import MAX_RANKED_PAGES, RRF_K
from .base import RetrievalRequest, SystemResult
from .classical import BM25System, DenseSystem, HybridRRFSystem


class MultiQuerySystem:
    """Original query + up to 4 generated queries fused with RRF (system 8).

    ``query_fn(query)`` supplies additional queries.  The original query is
    always first and counted separately in the trace.
    """

    def __init__(
        self,
        bm25: BM25System,
        dense: DenseSystem,
        *,
        query_fn: Callable[[str], Sequence[str]] | None = None,
        max_new_queries: int = 4,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.query_fn = query_fn
        self.max_new_queries = max_new_queries
        self._hybrid = HybridRRFSystem(bm25, dense)

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if self.query_fn is None:
            return SystemResult(status="not_run", error_reason="multi_query_generator_not_configured")
        if request.document_id not in self.dense.stores:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        extra = [str(q).strip() for q in self.query_fn(request.query) if str(q).strip()]
        queries = [request.query] + list(dict.fromkeys(extra))[: self.max_new_queries]
        page_lists: list[list[int]] = []
        query_traces: list[dict[str, object]] = []
        for index, query in enumerate(queries):
            result = self._hybrid.retrieve(RetrievalRequest(query=query, document_id=request.document_id))
            if result.status != "completed":
                return SystemResult(status=result.status, error_reason=result.error_reason)
            pages = list(result.final_ranked_pages)
            page_lists.append(pages)
            query_traces.append({"index": index, "query": query, "pages": pages})
        fused, info = rrf_fuse(page_lists, k=RRF_K)
        return SystemResult(
            final_ranked_pages=[page for page, _ in fused[:MAX_RANKED_PAGES]],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{"kind": "multi_query", "queries": query_traces, "rrf": info}],
            extra={"queries": queries, "rrf_info": info},
        )


class MultiHopSystem:
    """Up to 3 sequential retrieval hops fused with RRF (system 9).

    ``hop_fn(previous_query, step, visited_pages)`` returns the next query or
    ``None`` to stop.  No hop generator means ``not_run`` (no fabricated hops).
    """

    def __init__(
        self,
        bm25: BM25System,
        dense: DenseSystem,
        *,
        hop_fn: Callable[[str, int, list[int]], str | None] | None = None,
        max_steps: int = 3,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.hop_fn = hop_fn
        self.max_steps = max(1, min(int(max_steps), 3))
        self._hybrid = HybridRRFSystem(bm25, dense)

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if self.hop_fn is None:
            return SystemResult(status="not_run", error_reason="multi_hop_generator_not_configured")
        if request.document_id not in self.dense.stores:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        query = request.query
        page_lists: list[list[int]] = []
        visited: list[int] = []
        hops: list[dict[str, object]] = []
        for step in range(self.max_steps):
            result = self._hybrid.retrieve(RetrievalRequest(query=query, document_id=request.document_id))
            if result.status != "completed":
                return SystemResult(status=result.status, error_reason=result.error_reason)
            pages = list(result.final_ranked_pages)
            page_lists.append(pages)
            for page in pages:
                if page not in visited:
                    visited.append(page)
            hops.append({"step": step, "query": query, "pages": pages})
            if step == self.max_steps - 1:
                break
            next_query = self.hop_fn(query, step + 1, list(visited))
            if not next_query or not str(next_query).strip():
                break
            query = str(next_query).strip()
        fused, info = rrf_fuse(page_lists, k=RRF_K)
        return SystemResult(
            final_ranked_pages=[page for page, _ in fused[:MAX_RANKED_PAGES]],
            visited_pages=visited,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{"kind": "multi_hop", "hops": hops, "rrf": info}],
            extra={"hops": hops, "rrf_info": info},
        )


__all__ = ["MultiHopSystem", "MultiQuerySystem"]
