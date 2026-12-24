"""Visual/multimodal retrieval system adapters (registry IDs 19, 20, 21).

Heavy model/service dependencies (ColQwen2/colpali, ColiVara service, Gemini
Embedding 2) are not bundled and no paid or GPU execution happens here.  Each
adapter reports explicit ``not_run`` with a dependency status when its backend
is not available; a test/override can inject a backend callable.
"""
from __future__ import annotations

import importlib.util
import time
from typing import Any, Callable, Mapping, Sequence

from ..protocol import MAX_RANKED_PAGES
from .base import RetrievalRequest, SystemResult


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


class _VisualSystemBase:
    system_name = "visual"
    required_modules: tuple[str, ...] = ()
    requires_gpu_or_service = True

    def __init__(
        self,
        *,
        backend_fn: Callable[[RetrievalRequest], Sequence[int]] | None = None,
        page_count_by_document: Mapping[str, int] | None = None,
    ) -> None:
        self.backend_fn = backend_fn
        self.page_count_by_document = dict(page_count_by_document or {})

    def availability(self) -> dict[str, Any]:
        missing = [name for name in self.required_modules if not _module_available(name)]
        return {
            "system": self.system_name,
            "backend_injected": self.backend_fn is not None,
            "required_modules": list(self.required_modules),
            "missing_modules": missing,
            "requires_gpu_or_service": self.requires_gpu_or_service,
            "available": self.backend_fn is not None or not missing,
        }

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        status = self.availability()
        if self.backend_fn is None:
            return SystemResult(
                status="not_run",
                error_reason="requires_gpu_or_external_service",
                latency_ms=(time.perf_counter() - start) * 1000.0,
                extra={"availability": status},
            )
        raw = list(self.backend_fn(request))
        max_page = self.page_count_by_document.get(request.document_id)
        pages: list[int] = []
        for page in raw:
            if isinstance(page, bool) or not isinstance(page, int):
                raise ValueError(f"invalid_page:{page}")
            if max_page is not None and (page < 1 or page > max_page):
                raise ValueError(f"invalid_page:{page}")
            if page not in pages:
                pages.append(page)
        return SystemResult(
            final_ranked_pages=pages[:MAX_RANKED_PAGES],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            extra={"availability": status},
        )


class ColQwen2System(_VisualSystemBase):
    """ColQwen2/colpali visual retriever adapter (19); GPU/model required."""

    system_name = "colqwen2"
    required_modules = ("colpali_engine", "torch", "fitz")


class ColiVaraSystem(_VisualSystemBase):
    """ColiVara service adapter (20); external service required."""

    system_name = "colivara"
    required_modules = ()


class GeminiEmbedding2System(_VisualSystemBase):
    """Gemini Embedding 2 adapter (21); paid external API required (not called)."""

    system_name = "gemini_embedding_2"
    required_modules = ()


__all__ = ["ColQwen2System", "ColiVaraSystem", "GeminiEmbedding2System"]
