"""Metadata filter derived only from the query (§24, DENETIM §6.7)."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping, Sequence

from ..corpus.pages import extract_page_metadata

FILTER_PATTERNS = {
    "article": re.compile(r"\b(?:madde|m\.)\s*(\d+[a-z]?)", re.IGNORECASE),
    "section": re.compile(r"\b(?:bölüm|kısım|başlık)\s*([0-9ivxlc]+)", re.IGNORECASE),
    "figure": re.compile(r"\b(?:şekil|grafik|çizelge)\s*(\d+)", re.IGNORECASE),
    "table": re.compile(r"\btablo\s*(\d+)", re.IGNORECASE),
    "page": re.compile(r"\bsayfa\s*(\d+)", re.IGNORECASE),
}
REFERENCE_QUERY_PATTERN = re.compile(r"\b(?:kaynakça|kaynaklar|referanslar|kaynak\s+listesi)\b", re.IGNORECASE)


def extract_query_metadata_filter(query: str) -> dict[str, Any] | None:
    """Extract a structural filter from the query text only.

    No gold fields, question type, document metadata or annotations enter.
    """
    if not query:
        return None
    normalized = unicodedata.normalize("NFKC", query).casefold()
    normalized = normalized.translate(str.maketrans({"ı": "i", "İ": "i"}))
    filters: dict[str, Any] = {}
    for kind, pattern in FILTER_PATTERNS.items():
        match = pattern.search(normalized)
        if match:
            filters[kind] = match.group(1)
    if REFERENCE_QUERY_PATTERN.search(normalized):
        filters["reference"] = "true"
    if not filters:
        return None
    return {"source": "query_only", "filters": filters}


def page_matches_filter(page_meta: Mapping[str, Any], query_filter: Mapping[str, Any]) -> bool:
    filters = query_filter.get("filters") or {}
    for kind, value in filters.items():
        meta_value = page_meta.get(kind)
        if meta_value is None:
            return False
        if isinstance(meta_value, bool):
            if str(meta_value).casefold() != str(value).casefold():
                return False
        elif str(meta_value).casefold() != str(value).casefold():
            return False
    return True


def apply_query_metadata_filter(
    page_ids: Sequence[int],
    page_metadata: Mapping[int, Mapping[str, Any]],
    query: str,
    *,
    mode: str = "section_filter",
) -> tuple[list[int], dict[str, Any]]:
    """Apply the query-only filter; ``field_filter_noop`` is an explicit no-op control."""
    if mode not in ("section_filter", "reference_filter", "field_filter_noop", "none"):
        raise ValueError(f"unknown_metadata_filter_mode:{mode}")
    if mode in ("field_filter_noop", "none"):
        query_filter = extract_query_metadata_filter(query) if mode != "none" else None
        return list(page_ids), {
            "filter": query_filter,
            "mode": mode,
            "input_pages": len(page_ids),
            "kept_pages": len(page_ids),
            "eliminated_pages": 0,
            "noop_control": True,
        }
    query_filter = extract_query_metadata_filter(query)
    if mode == "reference_filter":
        if not query_filter:
            query_filter = {"source": "query_only", "filters": {}}
        # reference_filter only acts on reference queries; other query filters ignored.
        query_filter = {
            "source": "query_only",
            "filters": {"reference": "true"} if "reference" in (query_filter.get("filters") or {}) else {},
        }
        if not query_filter["filters"]:
            return list(page_ids), {
                "filter": None, "mode": mode, "input_pages": len(page_ids),
                "kept_pages": len(page_ids), "eliminated_pages": 0, "noop_control": False,
            }
    if query_filter is None:
        return list(page_ids), {
            "filter": None,
            "mode": mode,
            "input_pages": len(page_ids),
            "kept_pages": len(page_ids),
            "eliminated_pages": 0,
            "noop_control": False,
        }
    kept = [
        page for page in page_ids
        if page in page_metadata and page_matches_filter(page_metadata[page], query_filter)
    ]
    return kept, {
        "filter": query_filter,
        "mode": mode,
        "input_pages": len(page_ids),
        "kept_pages": len(kept),
        "eliminated_pages": len(page_ids) - len(kept),
        "noop_control": False,
    }


def build_page_metadata(pages: Mapping[int, str]) -> dict[int, dict[str, Any]]:
    """Build query-independent page metadata from extracted page texts."""
    return {int(page): extract_page_metadata(int(page), text) for page, text in pages.items()}


def metadata_filter_effect(
    *,
    candidate_pages: Sequence[int],
    page_metadata: Mapping[int, Mapping[str, Any]],
    query: str,
    gold_pages: Sequence[int],
    mode: str = "section_filter",
) -> dict[str, Any]:
    """Evaluation-layer report: candidate reduction and gold elimination rate.

    ``gold_pages`` is used only to measure the effect after filtering; the
    filter itself only receives the query and page metadata.
    """
    kept, stats = apply_query_metadata_filter(candidate_pages, page_metadata, query, mode=mode)
    gold = {int(p) for p in gold_pages}
    eliminated_gold = sorted(gold - set(kept))
    return {
        **stats,
        "gold_pages": len(gold),
        "gold_eliminated": eliminated_gold,
        "gold_elimination_rate": len(eliminated_gold) / len(gold) if gold else None,
        "field_filter_noop_control": mode == "field_filter_noop",
    }
