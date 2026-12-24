"""Diagnostic baselines and oracle controls outside the 21 systems (Ö28, Ö19)."""
from __future__ import annotations

import hashlib
import itertools
from typing import Any, Mapping, Sequence

from ..evaluate.evidence import normalize_evidence_groups
from ..protocol import MAIN_SEED, MAX_EVIDENCE_PAGES


def first_five(page_count: int, k: int = 5) -> list[int]:
    return list(range(1, min(k, page_count) + 1))


def random_order(query: str, document_id: str, page_count: int, seed: int = MAIN_SEED) -> list[int]:
    pages = list(range(1, page_count + 1))
    keyed = sorted(
        pages,
        key=lambda page: hashlib.sha256(
            f"{seed}|{document_id}|{query}|{page}".encode("utf-8")
        ).hexdigest(),
    )
    return keyed


def page_position(page_count: int, k: int = 5) -> list[int]:
    """Same as first_five but explicitly recorded as position diagnostic."""
    return first_five(page_count, k)


def no_evidence_control() -> list[int]:
    return []


def title_bm25(
    page_titles: Mapping[int, str],
    query: str,
    *,
    k: int = 10,
) -> list[int]:
    from ..questions.filters import normalize_turkish

    query_terms = set(normalize_turkish(query).split())
    scores = []
    for page, title in page_titles.items():
        terms = normalize_turkish(title).split()
        overlap = sum(1 for term in terms if term in query_terms)
        scores.append((int(page), overlap, len(terms)))
    scores.sort(key=lambda item: (-item[1], item[0]))
    return [page for page, overlap, _ in scores if overlap > 0][:k]


def deterministic_shortest_sufficient_pages(
    evidence_groups: Sequence[Mapping[str, Any]],
    *,
    max_pages: int = MAX_EVIDENCE_PAGES,
) -> dict[str, Any]:
    """Exact shortest sufficient page set for oracle evaluation (Ö19).

    Ties break by lexicographic order of the ascending page list.  Sets longer
    than five pages are flagged explicitly.
    """
    groups = normalize_evidence_groups(evidence_groups)
    gold_pages = sorted(
        {page for group in groups for alt in group["alternatives"] for page in alt}
    )
    for size in range(1, len(gold_pages) + 1):
        solutions: list[tuple[int, ...]] = []
        for candidate in itertools.combinations(gold_pages, size):
            placed = set(candidate)
            if all(any(set(alt).issubset(placed) for alt in group["alternatives"]) for group in groups):
                solutions.append(candidate)
        if solutions:
            chosen = list(min(solutions))
            return {
                "pages": chosen,
                "size": size,
                "exceeds_five": len(chosen) > max_pages,
                "max_pages_threshold": max_pages,
                "gold_page_count": len(gold_pages),
            }
    raise ValueError("No sufficient page set exists among gold pages")


def oracle_ranking(question: Mapping[str, Any]) -> dict[str, Any]:
    """Oracle ranking lives in the evaluation layer, never in system input."""
    if not question.get("answerable", True):
        raise ValueError("Unanswerable questions have no oracle evidence set")
    result = deterministic_shortest_sufficient_pages(question.get("evidence_groups") or [])
    return {
        "ranked_pages": result["pages"],
        "exceeds_five": result["exceeds_five"],
        "size": result["size"],
    }
