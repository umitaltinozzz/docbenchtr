"""Postprocessing-axis variants (CPU-testable, injected models only)."""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

from ..protocol import MAX_RANKED_PAGES

POSTPROCESSING_VARIANTS = ("none", "llm_rerank", "cross_encoder_rerank", "context_compression")


class PostprocessingUnavailable(RuntimeError):
    """Raised when a variant requires a scorer/compressor input not provided."""


def cross_encoder_rerank(
    query: str,
    candidates: Sequence[int],
    page_texts: Mapping[int, str],
    *,
    score_fn: Callable[[str, str], float] | None = None,
) -> dict[str, Any]:
    if score_fn is None:
        raise PostprocessingUnavailable("cross_encoder_score_fn_not_configured")
    scored = []
    for rank, page in enumerate(candidates):
        text = str(page_texts.get(int(page), "") or "")
        score = float(score_fn(query, text))
        scored.append((score, -rank, int(page)))
    scored.sort(reverse=True)
    return {
        "variant": "cross_encoder_rerank",
        "available": True,
        "ranked_pages": [page for _, _, page in scored][:MAX_RANKED_PAGES],
        "scores": [score for score, _, _ in scored[:MAX_RANKED_PAGES]],
    }


def llm_rerank(
    query: str,
    candidates: Sequence[int],
    *,
    rank_fn: Callable[[str, list[int]], Sequence[int]] | None = None,
) -> dict[str, Any]:
    if rank_fn is None:
        raise PostprocessingUnavailable("llm_rank_fn_not_configured")
    pool = list(dict.fromkeys(int(p) for p in candidates))
    ranked = [int(p) for p in rank_fn(query, pool) if int(p) in set(pool)]
    ranked = list(dict.fromkeys(ranked))[:MAX_RANKED_PAGES]
    return {"variant": "llm_rerank", "available": True, "ranked_pages": ranked, "candidate_pool": pool}


def _compress_page(query: str, text: str, *, max_chars: int) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]
    if not sentences:
        return ""
    query_terms = {t for t in re.findall(r"\w+", (query or "").casefold()) if len(t) > 2}

    def score(sentence: str) -> tuple[int, int]:
        terms = set(re.findall(r"\w+", sentence.casefold()))
        return (len(terms & query_terms), -len(sentence))

    ordered = sorted(range(len(sentences)), key=lambda i: (-score(sentences[i])[0], i))
    selected: list[int] = []
    used = 0
    for index in ordered:
        length = len(sentences[index]) + 1
        if used + length <= max_chars:
            selected.append(index)
            used += length
    if not selected:
        # No whole sentence fits the budget: keep the most query-relevant prefix.
        best = sentences[ordered[0]]
        return best[:max_chars].rstrip()
    selected.sort()
    return " ".join(sentences[i] for i in selected)[:max_chars]


def context_compression(
    query: str,
    candidates: Sequence[int],
    page_texts: Mapping[int, str],
    *,
    max_chars_per_page: int = 600,
) -> dict[str, Any]:
    compressed = {}
    for page in candidates:
        compressed[int(page)] = _compress_page(query, str(page_texts.get(int(page), "") or ""), max_chars=max_chars_per_page)
    return {"variant": "context_compression", "available": True, "compressed_pages": compressed}


def apply_postprocessing_variant(
    variant: str,
    query: str,
    candidates: Sequence[int],
    page_texts: Mapping[int, str] | None = None,
    *,
    rank_fn: Callable[[str, list[int]], Sequence[int]] | None = None,
    score_fn: Callable[[str, str], float] | None = None,
    max_chars_per_page: int = 600,
) -> dict[str, Any]:
    if variant not in POSTPROCESSING_VARIANTS:
        raise ValueError(f"unknown_postprocessing_variant:{variant}")
    if variant == "none":
        return {"variant": variant, "available": True, "ranked_pages": list(candidates)[:MAX_RANKED_PAGES]}
    if variant == "llm_rerank":
        return llm_rerank(query, candidates, rank_fn=rank_fn)
    if variant == "cross_encoder_rerank":
        return cross_encoder_rerank(query, candidates, page_texts or {}, score_fn=score_fn)
    return context_compression(query, candidates, page_texts or {}, max_chars_per_page=max_chars_per_page)


__all__ = [
    "POSTPROCESSING_VARIANTS",
    "PostprocessingUnavailable",
    "apply_postprocessing_variant",
    "context_compression",
    "cross_encoder_rerank",
    "llm_rerank",
]
