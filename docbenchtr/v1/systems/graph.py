"""Graph RAG adapters (registry IDs 13 and 14).

These adapters implement the graph construction/storage and source-provenance
contract on CPU.  Entity/relation extraction and local/hybrid search are
injected callables; without them the adapters report ``not_run`` instead of
fabricating a graph or an answer.  Official Microsoft graphrag / LightRAG
packages are not bundled.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

from ..protocol import MAX_RANKED_PAGES
from .base import InvalidRankingError, RetrievalRequest, SystemResult


class EntityGraphIndex:
    """Small entity graph with text-unit provenance back to physical pages."""

    def __init__(self, document_id: str, page_count: int) -> None:
        self.document_id = document_id
        self.page_count = page_count
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self.text_units: dict[str, dict[str, Any]] = {}

    def build(
        self,
        pages: Mapping[int, str],
        extract_fn: Callable[[int, str], Sequence[Mapping[str, Any]]],
    ) -> None:
        for raw_page in sorted(int(p) for p in pages):
            text = str(pages.get(raw_page) or pages.get(str(raw_page)) or "")
            if not text.strip():
                continue
            extracted = extract_fn(raw_page, text)
            for item in extracted or []:
                unit_id = str(item.get("text_unit_id") or f"{self.document_id}:p{raw_page}:u{len(self.text_units)}")
                source_pages = [int(p) for p in (item.get("source_pages") or [raw_page])]
                self.text_units[unit_id] = {
                    "text_unit_id": unit_id,
                    "text": str(item.get("text") or text),
                    "source_pages": source_pages,
                }
                for entity in item.get("entities") or []:
                    node_id = str(entity)
                    node = self.nodes.setdefault(node_id, {"id": node_id, "source_pages": [], "text_units": []})
                    for page in source_pages:
                        if page not in node["source_pages"]:
                            node["source_pages"].append(page)
                    if unit_id not in node["text_units"]:
                        node["text_units"].append(unit_id)
                for edge in item.get("relations") or []:
                    if isinstance(edge, Mapping):
                        source = str(edge.get("source"))
                        target = str(edge.get("target"))
                    else:
                        source, target = str(edge[0]), str(edge[1])
                    self.edges.append({
                        "source": source,
                        "target": target,
                        "text_unit_id": unit_id,
                        "source_pages": source_pages,
                    })

    def resolve_source_pages(self, items: Sequence[Any]) -> list[int]:
        pages: list[int] = []
        for item in items:
            if isinstance(item, bool):
                raise InvalidRankingError("invalid_page_type")
            if isinstance(item, int):
                if item < 1 or item > self.page_count:
                    raise InvalidRankingError(f"invalid_page:{item}")
                if item not in pages:
                    pages.append(item)
                continue
            key = str(item)
            if key in self.text_units:
                for page in self.text_units[key]["source_pages"]:
                    if page not in pages:
                        pages.append(page)
                continue
            if key in self.nodes:
                for page in self.nodes[key]["source_pages"]:
                    if page not in pages:
                        pages.append(page)
                continue
            raise InvalidRankingError(f"unknown_graph_source:{key}")
        return pages


class _GraphSystemBase:
    mode: str = "local"

    def __init__(
        self,
        pages_by_document: Mapping[str, Mapping[int, str]],
        *,
        extract_fn: Callable[[int, str], Sequence[Mapping[str, Any]]] | None = None,
        search_fn: Callable[[str, EntityGraphIndex, str, int], Sequence[Any]] | None = None,
        top_k: int = 10,
    ) -> None:
        self.pages_by_document = pages_by_document
        self.extract_fn = extract_fn
        self.search_fn = search_fn
        self.top_k = top_k
        self.graphs: dict[str, EntityGraphIndex] = {}
        if extract_fn is not None:
            for document_id, pages in pages_by_document.items():
                page_numbers = [int(p) for p in pages]
                page_count = max(page_numbers) if page_numbers else 0
                graph = EntityGraphIndex(document_id, page_count)
                graph.build(pages, extract_fn)
                self.graphs[document_id] = graph

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if self.extract_fn is None:
            return SystemResult(status="not_run", error_reason="graph_extractor_not_configured")
        if self.search_fn is None:
            return SystemResult(status="not_run", error_reason="graph_search_not_configured")
        graph = self.graphs.get(request.document_id)
        if graph is None:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        selected = list(self.search_fn(request.query, graph, self.mode, self.top_k))
        pages = graph.resolve_source_pages(selected)
        return SystemResult(
            final_ranked_pages=pages[:MAX_RANKED_PAGES],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{
                "kind": f"graph_{self.mode}",
                "selected": [str(s) for s in selected],
                "node_count": len(graph.nodes),
                "edge_count": len(graph.edges),
                "text_unit_count": len(graph.text_units),
            }],
            extra={"node_count": len(graph.nodes), "edge_count": len(graph.edges)},
        )


class GraphRAGSystem(_GraphSystemBase):
    """Microsoft GraphRAG local-search adapter with provenance (13)."""

    mode = "local"


class LightRAGSystem(_GraphSystemBase):
    """LightRAG-style hybrid graph retrieval adapter with provenance (14)."""

    mode = "hybrid"


__all__ = ["EntityGraphIndex", "GraphRAGSystem", "LightRAGSystem"]
