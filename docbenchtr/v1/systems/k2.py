"""K2 long-context reference system (registry ID 18)."""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

from ..chunking.windows import SimpleTokenizer
from ..protocol import MAX_RANKED_PAGES
from .base import RetrievalRequest, SystemResult


def compile_full_document(pages: Mapping[int, str]) -> str:
    """Compile every physical page in order with explicit ``[Sayfa n]`` labels."""
    parts = []
    for raw_page in sorted(int(p) for p in pages):
        text = str(pages.get(raw_page) or pages.get(str(raw_page)) or "")
        parts.append(f"[Sayfa {raw_page}]\n{text}")
    return "\n\n".join(parts)


class K2LongContextSystem:
    """Full-document long-context reference with fit/coverage accounting.

    The compiled document is never silently truncated.  Without an injected
    ranker the prepared fit statistics are returned with ``not_run``.
    """

    def __init__(
        self,
        pages_by_document: Mapping[str, Mapping[int, str]],
        *,
        tokenizer: Any = None,
        max_context_tokens: int = 32768,
        rank_fn: Callable[[str, str, int], Sequence[int]] | None = None,
    ) -> None:
        self.pages_by_document = pages_by_document
        self.tokenizer = tokenizer or SimpleTokenizer()
        self.max_context_tokens = int(max_context_tokens)
        self.rank_fn = rank_fn

    def prepare_document(self, document_id: str) -> dict[str, Any]:
        pages = self.pages_by_document.get(document_id)
        if pages is None:
            raise KeyError("document_not_indexed")
        ordered = sorted(int(p) for p in pages)
        compiled = compile_full_document(pages)
        total_tokens = int(self.tokenizer.count(compiled))
        fits = total_tokens <= self.max_context_tokens
        fitted_pages = 0
        used_tokens = 0
        if fits:
            fitted_pages = len(ordered)
        else:
            for page in ordered:
                text = str(pages.get(page) or pages.get(str(page)) or "")
                page_tokens = int(self.tokenizer.count(f"[Sayfa {page}]\n{text}\n\n"))
                if used_tokens + page_tokens > self.max_context_tokens:
                    break
                used_tokens += page_tokens
                fitted_pages += 1
        return {
            "document_id": document_id,
            "page_count": len(ordered),
            "text": compiled,
            "total_tokens": total_tokens,
            "max_context_tokens": self.max_context_tokens,
            "fits": fits,
            "fitted_pages": fitted_pages,
            "coverage_ratio": (fitted_pages / len(ordered)) if ordered else 1.0,
            "truncated": False,
        }

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if request.document_id not in self.pages_by_document:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        prepared = self.prepare_document(request.document_id)
        stats = {
            "page_count": prepared["page_count"],
            "total_tokens": prepared["total_tokens"],
            "max_context_tokens": prepared["max_context_tokens"],
            "fits": prepared["fits"],
            "fitted_pages": prepared["fitted_pages"],
            "coverage_ratio": prepared["coverage_ratio"],
            "truncated": False,
        }
        if self.rank_fn is None:
            return SystemResult(
                status="not_run",
                error_reason="long_context_ranker_not_configured",
                latency_ms=(time.perf_counter() - start) * 1000.0,
                extra={"long_context": stats},
            )
        ranked = list(self.rank_fn(request.query, prepared["text"], prepared["page_count"]))
        pages: list[int] = []
        for raw in ranked:
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1 or raw > prepared["page_count"]:
                raise ValueError(f"invalid_page:{raw}")
            if raw not in pages:
                pages.append(raw)
        return SystemResult(
            final_ranked_pages=pages[:MAX_RANKED_PAGES],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{"kind": "k2_long_context", **stats}],
            extra={"long_context": stats},
        )


__all__ = ["K2LongContextSystem", "compile_full_document"]
