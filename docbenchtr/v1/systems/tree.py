"""Tree-based retrieval systems (registry IDs 10 and 11)."""
from __future__ import annotations

import re
import time
from typing import Any, Callable, Mapping, Sequence

from ..chunking.structure import ChunkUnit, detect_headings, resolve_node_source_pages
from ..protocol import MAX_RANKED_PAGES
from .base import InvalidRankingError, RetrievalRequest, SystemResult


def _lexical_score(query: str, text: str) -> float:
    query_terms = {t for t in re.findall(r"\w+", (query or "").casefold()) if len(t) > 2}
    text_terms = set(re.findall(r"\w+", (text or "").casefold()))
    if not query_terms:
        return 0.0
    return len(query_terms & text_terms) / len(query_terms)


def build_raptor_tree(
    units: Sequence[ChunkUnit],
    summarize_fn: Callable[[Sequence[str]], str] | None,
    *,
    group_size: int = 4,
    summarize_batch: Callable[[list[list[str]]], list[str]] | None = None,
) -> dict[str, Any]:
    """Deterministic bottom-up RAPTOR tree; leaves keep chunk-id provenance."""
    if summarize_fn is None:
        raise ValueError("summarize_fn is required")
    if group_size < 2:
        raise ValueError("group_size must be >= 2")
    nodes: list[dict[str, Any]] = []
    leaf_to_page: dict[str, int] = {}
    current_ids: list[str] = []
    for unit in units:
        node_id = unit.chunk_id
        leaf_to_page[node_id] = int(unit.page_number)
        nodes.append({
            "node_id": node_id,
            "level": 0,
            "text": unit.text,
            "source_leaf_ids": [node_id],
            "children": [],
        })
        current_ids.append(node_id)
    by_id = {node["node_id"]: node for node in nodes}
    level = 0
    while len(current_ids) > 1:
        level += 1
        next_ids: list[str] = []
        batches = [
            [by_id[node_id]["text"] for node_id in current_ids[i:i + group_size]]
            for i in range(0, len(current_ids), group_size)
        ]
        values = summarize_batch(batches) if summarize_batch else [summarize_fn(parts) for parts in batches]
        if len(values) != len(batches):
            raise ValueError("Missing RAPTOR summary")
        for index in range(0, len(current_ids), group_size):
            group = current_ids[index:index + group_size]
            parent_id = f"raptor_L{level}_{index // group_size}"
            source_leaves: list[str] = []
            for node_id in group:
                for leaf in by_id[node_id]["source_leaf_ids"]:
                    if leaf not in source_leaves:
                        source_leaves.append(leaf)
            parent = {
                "node_id": parent_id,
                "level": level,
                "text": str(values[index // group_size]),
                "source_leaf_ids": source_leaves,
                "children": list(group),
            }
            nodes.append(parent)
            by_id[parent_id] = parent
            next_ids.append(parent_id)
        current_ids = next_ids
        if level > 32:  # defensive guard
            raise ValueError("raptor tree depth exceeded")
    return {"nodes": nodes, "root_ids": current_ids, "leaf_to_page": leaf_to_page, "by_id": by_id}


class RaptorSystem:
    """RAPTOR: retrieve summary/leaf nodes and project back to source pages (10).

    Building the tree requires an injected summarizer; retrieval uses an
    injected or built-in deterministic lexical node scorer.  No model is
    downloaded or called.
    """

    def __init__(
        self,
        units_by_document: Mapping[str, Sequence[ChunkUnit]],
        *,
        summarize_fn: Callable[[Sequence[str]], str] | None = None,
        score_fn: Callable[[str, str], float] | None = None,
        group_size: int = 4,
        summarize_batch: Callable[[list[list[str]]], list[str]] | None = None,
    ) -> None:
        self.trees: dict[str, dict[str, Any]] = {}
        self.score_fn = score_fn or _lexical_score
        if summarize_fn is not None:
            for document_id, units in units_by_document.items():
                self.trees[document_id] = build_raptor_tree(
                    units, summarize_fn, group_size=group_size, summarize_batch=summarize_batch
                )

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if self.trees is None or request.document_id not in self.trees:
            return SystemResult(status="not_run", error_reason="raptor_summarizer_not_configured")
        tree = self.trees[request.document_id]
        scored: list[tuple[float, dict[str, Any]]] = []
        for node in tree["nodes"]:
            scored.append((float(self.score_fn(request.query, node["text"])), node))
        scored.sort(key=lambda item: (-item[0], item[1]["node_id"]))
        page_scores: dict[int, float] = {}
        provenance: list[dict[str, Any]] = []
        for score, node in scored[:30]:
            resolved = resolve_node_source_pages(node, tree["leaf_to_page"])
            for page in resolved["pages"]:
                if page not in page_scores or score > page_scores[page]:
                    page_scores[page] = score
            provenance.append({
                "node_id": node["node_id"],
                "level": node["level"],
                "score": score,
                "pages": resolved["pages"],
                "method": resolved["method"],
            })
        ordered = sorted(page_scores.items(), key=lambda item: (-item[1], item[0]))
        return SystemResult(
            final_ranked_pages=[page for page, _ in ordered[:MAX_RANKED_PAGES]],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{"kind": "raptor_tree", "nodes_scored": len(tree["nodes"]), "provenance": provenance[:10]}],
            extra={"tree_node_count": len(tree["nodes"])},
        )


def build_page_tree(
    pages_by_document: Mapping[str, Mapping[int, str]],
    *,
    group_size: int = 4,
) -> dict[str, dict[str, Any]]:
    """Build a compact page-range tree per document (root -> groups -> pages)."""
    trees: dict[str, dict[str, Any]] = {}
    for document_id, pages in pages_by_document.items():
        ordered = sorted(int(p) for p in pages)
        nodes: list[dict[str, Any]] = []
        leaf_to_page: dict[str, int] = {}
        current_ids: list[str] = []
        for page in ordered:
            leaf_id = f"p{page}"
            leaf_to_page[leaf_id] = page
            text = str(pages.get(page) or pages.get(str(page)) or "")
            headings = detect_headings(text)
            title = headings[0][1] if headings else (text.strip().splitlines()[:1] or [f"Sayfa {page}"])[0][:120]
            nodes.append({
                "node_id": leaf_id,
                "level": 0,
                "title": title,
                "text": text,
                "start_page": page,
                "end_page": page,
                "source_leaf_ids": [leaf_id],
                "children": [],
            })
            current_ids.append(leaf_id)
        by_id = {node["node_id"]: node for node in nodes}
        level = 0
        while len(current_ids) > 1:
            level += 1
            next_ids: list[str] = []
            for index in range(0, len(current_ids), group_size):
                group = current_ids[index:index + group_size]
                parent_id = f"tree_L{level}_{index // group_size}"
                leaves: list[str] = []
                for node_id in group:
                    for leaf in by_id[node_id]["source_leaf_ids"]:
                        if leaf not in leaves:
                            leaves.append(leaf)
                start_page = min(by_id[n]["start_page"] for n in group)
                end_page = max(by_id[n]["end_page"] for n in group)
                parent = {
                    "node_id": parent_id,
                    "level": level,
                    "title": f"Sayfa {start_page}-{end_page}",
                    "text": "\n".join(by_id[n]["title"] for n in group),
                    "start_page": start_page,
                    "end_page": end_page,
                    "source_leaf_ids": leaves,
                    "children": list(group),
                }
                nodes.append(parent)
                by_id[parent_id] = parent
                next_ids.append(parent_id)
            current_ids = next_ids
        trees[document_id] = {"nodes": nodes, "by_id": by_id, "root_ids": current_ids, "leaf_to_page": leaf_to_page}
    return trees


class PageIndexTreeSearchSystem:
    """PageIndex-style tree search with injected LLM navigation (system 11).

    ``search_fn(query, tree)`` must return node ids or page numbers chosen by
    the tree search LLM.  Without it the system reports ``not_run``.  Resolved
    node pages are recorded together with any natural range expansion info.
    """

    def __init__(
        self,
        pages_by_document: Mapping[str, Mapping[int, str]],
        *,
        search_fn: Callable[[str, dict[str, Any]], Sequence[Any]] | None = None,
        group_size: int = 4,
    ) -> None:
        self.trees = build_page_tree(pages_by_document, group_size=group_size)
        self.search_fn = search_fn

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if self.search_fn is None:
            return SystemResult(status="not_run", error_reason="llm_tree_search_not_configured")
        tree = self.trees.get(request.document_id)
        if tree is None:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        selected = list(self.search_fn(request.query, tree))
        pages: list[int] = []
        trace: list[dict[str, Any]] = []
        for raw in selected:
            if isinstance(raw, bool):
                raise InvalidRankingError("invalid_page_type")
            if isinstance(raw, int):
                if raw < 1 or raw > max(tree["leaf_to_page"].values()):
                    raise InvalidRankingError(f"invalid_page:{raw}")
                if raw not in pages:
                    pages.append(raw)
                trace.append({"kind": "page", "page": raw})
                continue
            node = tree["by_id"].get(str(raw))
            if node is None:
                raise InvalidRankingError(f"unknown_node:{raw}")
            resolved = resolve_node_source_pages(node, tree["leaf_to_page"])
            for page in resolved["pages"]:
                if page not in pages:
                    pages.append(page)
            trace.append({
                "kind": "node",
                "node_id": node["node_id"],
                "pages": resolved["pages"],
                "expansion_rule": resolved.get("expansion_rule"),
                "expansion_width": resolved.get("expansion_width"),
            })
        return SystemResult(
            final_ranked_pages=pages[:MAX_RANKED_PAGES],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[{"kind": "pageindex_tree_search", "selected": trace}],
            extra={"tree_node_count": len(tree["nodes"])},
        )


__all__ = ["PageIndexTreeSearchSystem", "RaptorSystem", "build_page_tree", "build_raptor_tree"]
