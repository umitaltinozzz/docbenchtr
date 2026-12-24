"""Self-reflective and corrective retrieval-inspired systems (IDs 15, 16)."""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

from ..protocol import MAX_RANKED_PAGES
from .base import RetrievalRequest, SystemResult


def _validate_pages(pages: Sequence[Any], max_page: int) -> list[int]:
    cleaned: list[int] = []
    for raw in pages:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1 or raw > max_page:
            raise ValueError(f"invalid_page:{raw}")
        if raw not in cleaned:
            cleaned.append(raw)
    return cleaned[:MAX_RANKED_PAGES]


class SelfRAGInspiredSystem:
    """Prompted self-reflection loop around any base retriever (15).

    ``reflect_fn(query, pages, attempt)`` returns a mapping with
    ``sufficient`` (bool), optional ``query`` (next query) and optional
    ``selected_pages``.  At most ``max_cycles`` retrieval cycles run.
    """

    def __init__(
        self,
        base_system: Any,
        *,
        reflect_fn: Callable[[str, list[int], int], Mapping[str, Any]] | None = None,
        max_cycles: int = 2,
        page_count_by_document: Mapping[str, int] | None = None,
    ) -> None:
        self.base_system = base_system
        self.reflect_fn = reflect_fn
        self.max_cycles = max(1, int(max_cycles))
        self.page_count_by_document = dict(page_count_by_document or {})

    def _max_page(self, document_id: str) -> int:
        if document_id in self.page_count_by_document:
            return int(self.page_count_by_document[document_id])
        return 100_000

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if self.reflect_fn is None:
            return SystemResult(status="not_run", error_reason="reflection_llm_not_configured")
        query = request.query
        trace: list[dict[str, Any]] = []
        pages: list[int] = []
        for cycle in range(self.max_cycles):
            base = self.base_system.retrieve(RetrievalRequest(query=query, document_id=request.document_id))
            if base.status != "completed":
                return SystemResult(status=base.status, error_reason=base.error_reason)
            pages = list(base.final_ranked_pages)
            reflection = dict(self.reflect_fn(query, list(pages), cycle) or {})
            sufficient = bool(reflection.get("sufficient"))
            selected = reflection.get("selected_pages")
            if selected is not None:
                pages = _validate_pages(list(selected), self._max_page(request.document_id))
            trace.append({
                "cycle": cycle,
                "query": query,
                "retrieved": list(base.final_ranked_pages),
                "sufficient": sufficient,
                "selected": list(pages),
            })
            if sufficient:
                break
            next_query = reflection.get("query")
            if not next_query or not str(next_query).strip() or cycle == self.max_cycles - 1:
                break
            query = str(next_query).strip()
        return SystemResult(
            final_ranked_pages=pages[:MAX_RANKED_PAGES],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{"kind": "self_reflective", "cycles": trace}],
            extra={"cycles": len(trace)},
        )


class CRAGInspiredSystem:
    """Closed-corpus corrective loop around any base retriever (16).

    ``evaluator_fn(query, pages)`` returns ``confidence`` (high/low) and
    optional ``keep_pages``.  On low confidence, ``corrector_fn(query, pages)``
    may propose a replacement ranking from the same closed corpus; no web or
    external search exists.
    """

    def __init__(
        self,
        base_system: Any,
        *,
        evaluator_fn: Callable[[str, list[int]], Mapping[str, Any]] | None = None,
        corrector_fn: Callable[[str, list[int]], Sequence[int]] | None = None,
        page_count_by_document: Mapping[str, int] | None = None,
    ) -> None:
        self.base_system = base_system
        self.evaluator_fn = evaluator_fn
        self.corrector_fn = corrector_fn
        self.page_count_by_document = dict(page_count_by_document or {})

    def _max_page(self, document_id: str) -> int:
        return int(self.page_count_by_document.get(document_id, 100_000))

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if self.evaluator_fn is None:
            return SystemResult(status="not_run", error_reason="corrective_evaluator_not_configured")
        base = self.base_system.retrieve(request)
        if base.status != "completed":
            return SystemResult(status=base.status, error_reason=base.error_reason)
        initial = list(base.final_ranked_pages)
        evaluation = dict(self.evaluator_fn(request.query, list(initial)) or {})
        confidence = str(evaluation.get("confidence", "low"))
        trace: list[dict[str, Any]] = [{"stage": "evaluate", "confidence": confidence}]
        pages = initial
        if confidence == "high":
            keep = evaluation.get("keep_pages")
            if keep is not None:
                pages = _validate_pages(list(keep), self._max_page(request.document_id))
        elif self.corrector_fn is not None:
            corrected = list(self.corrector_fn(request.query, list(initial)))
            pages = _validate_pages(corrected, self._max_page(request.document_id))
            trace.append({"stage": "correct", "pages": pages})
        return SystemResult(
            final_ranked_pages=pages[:MAX_RANKED_PAGES],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{"kind": "corrective_closed_corpus", "trace": trace}],
            extra={"confidence": confidence, "closed_corpus_only": True},
        )


__all__ = ["CRAGInspiredSystem", "SelfRAGInspiredSystem"]
