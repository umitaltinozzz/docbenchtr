"""Query-axis variants with an injected LLM callable (CPU-testable)."""
from __future__ import annotations

import re
from typing import Any, Callable, Sequence

QUERY_VARIANTS = ("original", "rewrite", "hyde", "multi_query", "decomposition")


class QueryVariantUnavailable(RuntimeError):
    """Raised when a query variant requires an LLM callable that was not provided."""


def _require_llm(variant: str, llm_fn: Callable[[str], str] | None) -> Callable[[str], str]:
    if llm_fn is None:
        raise QueryVariantUnavailable(f"query_variant_requires_llm:{variant}")
    return llm_fn


def _lines(text: str, limit: int) -> list[str]:
    items = []
    for raw in str(text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", raw).strip()
        if line and line.casefold() != "none":
            items.append(line)
    return items[:limit]


def apply_query_variant(
    variant: str,
    query: str,
    *,
    llm_fn: Callable[[str], str] | None = None,
    max_new: int = 4,
) -> dict[str, Any]:
    """Return transformed query/queries with explicit availability trace."""
    if variant not in QUERY_VARIANTS:
        raise ValueError(f"unknown_query_variant:{variant}")
    if variant == "original":
        return {"variant": variant, "available": True, "query": query, "queries": [query], "applies_to": "all"}
    prompt_map = {
        "rewrite": "Aşağıdaki Türkçe soruyu anlamını değiştirmeden, arama için tek cümleyle yeniden yaz. Yalnız soruyu döndür:\n" + query,
        "hyde": "Aşağıdaki soruyu yanıtlayan kısa bir varsayımsal pasaj yaz. Yalnız pasajı döndür:\n" + query,
        "multi_query": f"Aşağıdaki Türkçe soruya eşdeğer en fazla {max_new} farklı arama sorusu üret. Her satıra bir soru yaz:\n" + query,
        "decomposition": f"Aşağıdaki Türkçe soruyu yanıtlamak için en fazla {max_new} alt soruya ayır. Her satıra bir soru yaz:\n" + query,
    }
    caller = _require_llm(variant, llm_fn)
    raw = str(caller(prompt_map[variant]) or "").strip()
    if variant == "rewrite":
        if not raw:
            raise QueryVariantUnavailable("empty_rewrite_output")
        return {"variant": variant, "available": True, "query": raw, "queries": [raw], "applies_to": "all"}
    if variant == "hyde":
        if not raw:
            raise QueryVariantUnavailable("empty_hyde_output")
        return {"variant": variant, "available": True, "query": query, "queries": [query], "hypothetical_passage": raw, "applies_to": "dense"}
    extra = _lines(raw, max_new)
    if not extra:
        raise QueryVariantUnavailable(f"empty_{variant}_output")
    queries = [query] + [q for q in extra if q != query][:max_new]
    return {
        "variant": variant,
        "available": True,
        "query": query,
        "queries": queries,
        "subqueries": queries[1:] if variant == "decomposition" else [],
        "applies_to": "all",
    }


__all__ = ["QUERY_VARIANTS", "QueryVariantUnavailable", "apply_query_variant"]
