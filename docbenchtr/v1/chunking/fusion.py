"""Reciprocal rank fusion with deterministic tie handling (K2, Ö20)."""
from __future__ import annotations

from typing import Any, Sequence

from ..protocol import RRF_K


def _unique_in_order(values: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        page = int(value)
        if page not in seen:
            seen.add(page)
            result.append(page)
    return result


def tie_rate(pages_with_scores: Sequence[tuple[int, float]]) -> float:
    """Fraction of adjacent ranked pairs sharing an equal score."""
    if len(pages_with_scores) < 2:
        return 0.0
    ties = sum(
        1
        for (_, left), (_, right) in zip(pages_with_scores, pages_with_scores[1:])
        if left == right
    )
    return ties / (len(pages_with_scores) - 1)


def rrf_fuse(
    ranked_lists: Sequence[Sequence[int]],
    *,
    k: int = RRF_K,
    page_ids: set[int] | None = None,
) -> tuple[list[tuple[int, float]], dict[str, Any]]:
    """Fuse page rankings via RRF; ties break by smaller physical page.

    Missing ranks receive no score (they are not filled from another method).
    """
    if k < 0:
        raise ValueError("RRF k must be non-negative")
    scores: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, page in enumerate(_unique_in_order(ranking), start=1):
            if page_ids is not None and page not in page_ids:
                raise ValueError(f"Page {page} is outside the document page set")
            scores[page] = scores.get(page, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    info = {
        "rrf_k": k,
        "channel_count": len(ranked_lists),
        "candidate_count": len(ordered),
        "tie_rate": tie_rate(ordered),
        "tie_break": "smaller_physical_page_first",
        "score_unit": "rrf_score",
    }
    return ordered, info


def fused_ranking(
    ranked_lists: Sequence[Sequence[int]],
    *,
    k: int = RRF_K,
    max_results: int = 10,
    page_ids: set[int] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    ordered, info = rrf_fuse(ranked_lists, k=k, page_ids=page_ids)
    pages = [page for page, _ in ordered[:max_results]]
    info["returned_count"] = len(pages)
    info["fused_pages"] = pages
    return pages, info
