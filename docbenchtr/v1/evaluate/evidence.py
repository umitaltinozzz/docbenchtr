"""Grouped evidence scoring (DENETIM K1, Ö11, Ö19).

Each required claim is a group.  An alternative is a set of physical pages
that together suffice for that claim.  A group is satisfied at k when any
alternative is completely contained in the first k returned pages.

Performance: bitmask group completion, cached IDCG DP shared across rankings
of the same canonical evidence groups, and one position map per scoring call.
Outputs are identical to the reference implementation (verified by
benchmarks/perf/verify_equivalence.py across 2,142 rankings).
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Sequence

MAX_EXACT_DP_PAGES = 16


def _unique_in_order(pages: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    append = result.append
    for page in pages:
        value = int(page)
        if value < 1:
            raise ValueError(f"Page numbers are one-based physical pages; got {page}")
        if value not in seen:
            seen.add(value)
            append(value)
    return result


def normalize_evidence_groups(groups: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not groups:
        raise ValueError("Answerable questions need at least one evidence group")
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for group in groups:
        group_id = str(group.get("id", ""))
        if not group_id or group_id in seen_ids:
            raise ValueError(f"Evidence group id missing or duplicate: {group_id!r}")
        seen_ids.add(group_id)
        alternatives = group.get("alternatives")
        if not alternatives:
            raise ValueError(f"Group {group_id} needs at least one alternative")
        clean_alternatives: list[list[int]] = []
        seen_alts: set[tuple[int, ...]] = set()
        for alternative in alternatives:
            if not alternative:
                raise ValueError(f"Group {group_id} has an empty alternative")
            pages = sorted({int(p) for p in alternative})
            if any(p < 1 for p in pages):
                raise ValueError("Page numbers must be positive physical pages")
            key = tuple(pages)
            if key not in seen_alts:
                seen_alts.add(key)
                clean_alternatives.append(pages)
        normalized.append({"id": group_id, "alternatives": clean_alternatives})
    return normalized


def _completed_groups(placed: set[int], groups: list[dict[str, Any]]) -> int:
    count = 0
    for group in groups:
        if any(set(alt).issubset(placed) for alt in group["alternatives"]):
            count += 1
    return count


def completion_rank_for_group(ranked_pages: Sequence[int], group: dict[str, Any]) -> int | None:
    positions = {page: index for index, page in enumerate(_unique_in_order(ranked_pages), start=1)}
    best: int | None = None
    for alternative in group["alternatives"]:
        if all(page in positions for page in alternative):
            rank = max(positions[page] for page in alternative)
            if best is None or rank < best:
                best = rank
    return best


def _canonical_groups_key(
    normalized: list[dict[str, Any]],
) -> tuple[tuple[tuple[tuple[int, ...], ...], ...]]:
    return (
        tuple(
            tuple(tuple(alternative) for alternative in group["alternatives"])
            for group in normalized
        ),
    )


@lru_cache(maxsize=4096)
def _idcg_from_canonical(
    canonical_key: tuple[Any, ...], cutoff: int
) -> float | None:
    groups = canonical_key[0]
    if not groups:
        return None
    gold_pages = sorted({page for group in groups for alt in group for page in alt})
    if len(gold_pages) > MAX_EXACT_DP_PAGES:
        raise ValueError(
            f"Exact group nDCG DP supports at most {MAX_EXACT_DP_PAGES} gold pages; "
            f"got {len(gold_pages)}"
        )
    index_of = {page: i for i, page in enumerate(gold_pages)}
    alt_masks: list[tuple[int, ...]] = []
    for group in groups:
        masks = []
        for alternative in group:
            mask = 0
            for page in alternative:
                mask |= 1 << index_of[page]
            masks.append(mask)
        alt_masks.append(tuple(masks))
    limit = min(cutoff, len(gold_pages))
    if limit == 0:
        return 0.0
    gold_count = len(gold_pages)
    completed_cache: dict[int, int] = {}

    def completed(mask: int) -> int:
        value = completed_cache.get(mask)
        if value is not None:
            return value
        count = 0
        for masks in alt_masks:
            for alt_mask in masks:
                if (mask & alt_mask) == alt_mask:
                    count += 1
                    break
        completed_cache[mask] = count
        return count

    completed_cache[0] = completed(0)
    best_cache: dict[int, float] = {}

    def best(mask: int) -> float:
        cached = best_cache.get(mask)
        if cached is not None:
            return cached
        placed_count = mask.bit_count()
        if placed_count >= limit:
            best_cache[mask] = 0.0
            return 0.0
        position = placed_count + 1
        discount = math.log2(position + 1)
        base_completed = completed(mask)
        best_value = 0.0
        for i in range(gold_count):
            bit = 1 << i
            if mask & bit:
                continue
            next_mask = mask | bit
            gain = completed(next_mask) - base_completed
            value = gain / discount + best(next_mask)
            if value > best_value:
                best_value = value
        best_cache[mask] = best_value
        return best_value

    return best(0)


def _idcg_dp(groups: list[dict[str, Any]], gold_pages: list[int], cutoff: int) -> float | None:
    if not groups:
        return None
    if len(gold_pages) > MAX_EXACT_DP_PAGES:
        # With disjoint single-page alternatives each rank can finish at most
        # one group. Choosing any one page per group attains this upper bound.
        alternatives = [alt for g in groups for alt in g["alternatives"]]
        if all(len(alt) == 1 for alt in alternatives) and len(
            {alt[0] for alt in alternatives}
        ) == len(alternatives):
            return sum(1 / math.log2(i + 2) for i in range(min(cutoff, len(groups))))
        raise ValueError(
            f"Exact group nDCG DP supports at most {MAX_EXACT_DP_PAGES} gold pages; "
            f"got {len(gold_pages)}"
        )
    return _idcg_from_canonical(_canonical_groups_key(groups), cutoff)


def _ndcg_with_normalized(
    ranking: list[int],
    normalized: list[dict[str, Any]],
    gold_pages: list[int],
    *,
    k: int,
) -> tuple[float | None, dict[str, Any]]:
    gold_index = {page: i for i, page in enumerate(gold_pages)}
    alt_masks: list[tuple[int, ...]] = []
    for group in normalized:
        masks = []
        for alternative in group["alternatives"]:
            mask = 0
            for page in alternative:
                mask |= 1 << gold_index[page]
            masks.append(mask)
        alt_masks.append(tuple(masks))

    def completed(mask: int) -> int:
        count = 0
        for masks in alt_masks:
            for alt_mask in masks:
                if (mask & alt_mask) == alt_mask:
                    count += 1
                    break
        return count

    placed_mask = 0
    completed_before = 0
    dcg = 0.0
    first_completion_rank = None
    for position, page in enumerate(ranking[:k], start=1):
        bit_index = gold_index.get(page)
        if bit_index is not None:
            placed_mask |= 1 << bit_index
        now = completed(placed_mask)
        gain = now - completed_before
        completed_before = now
        if gain:
            if first_completion_rank is None:
                first_completion_rank = position
            dcg += gain / math.log2(position + 1)
    idcg = _idcg_dp(normalized, gold_pages, k)
    if idcg is None or idcg == 0.0:
        return None, {
            "dcg": dcg,
            "idcg": idcg,
            "undefined_reason": "zero_idcg",
            "gold_pages": gold_pages,
            "first_completion_rank": first_completion_rank,
        }
    return dcg / idcg, {
        "dcg": dcg,
        "idcg": idcg,
        "undefined_reason": None,
        "gold_pages": gold_pages,
        "first_completion_rank": first_completion_rank,
    }


def ndcg_group_at_k(
    ranked_pages: Sequence[int],
    groups: Sequence[dict[str, Any]],
    *,
    k: int = 10,
) -> tuple[float | None, dict[str, Any]]:
    normalized = normalize_evidence_groups(groups)
    ranking = _unique_in_order(ranked_pages)
    gold_pages = sorted(
        {page for group in normalized for alt in group["alternatives"] for page in alt}
    )
    return _ndcg_with_normalized(ranking, normalized, gold_pages, k=k)


def standard_binary_ndcg(ranked_pages: Sequence[int], relevant_pages: Sequence[int], k: int = 10) -> float:
    relevant = set(int(p) for p in relevant_pages)
    ranking = _unique_in_order(ranked_pages)
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, page in enumerate(ranking[:k], start=1)
        if page in relevant
    )
    ideal_count = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def score_evidence(
    ranked_pages: Sequence[int],
    groups: Sequence[dict[str, Any]],
    *,
    ks: Sequence[int] = (1, 5, 10),
    rr_cutoff: int = 10,
    ndcg_cutoff: int = 10,
) -> dict[str, Any]:
    """Compute grouped Recall@k, Complete@k, RR@cutoff and group nDCG."""
    normalized = normalize_evidence_groups(groups)
    ranking = _unique_in_order(ranked_pages)
    result: dict[str, Any] = {
        "ranking_length": len(ranking),
        "group_count": len(normalized),
        "completed_groups_at_cutoff": {},
    }
    positions = {page: index for index, page in enumerate(ranking, start=1)}
    completion_ranks: list[int] = []
    for group in normalized:
        best_rank: int | None = None
        for alternative in group["alternatives"]:
            ranks = [positions.get(page) for page in alternative]
            if all(rank is not None for rank in ranks):
                rank = max(ranks)  # type: ignore[type-var]
                if best_rank is None or rank < best_rank:
                    best_rank = rank
        if best_rank is not None:
            completion_ranks.append(best_rank)
    group_count = len(normalized)
    for k in ks:
        satisfied = sum(1 for rank in completion_ranks if rank <= k)
        result[f"recall@{k}"] = satisfied / group_count
        result[f"complete@{k}"] = 1.0 if satisfied == group_count else 0.0
        result["completed_groups_at_cutoff"][f"k{k}"] = satisfied
    first_rank = min(completion_ranks) if completion_ranks else None
    result[f"rr@{rr_cutoff}"] = (
        1.0 / first_rank if first_rank is not None and first_rank <= rr_cutoff else 0.0
    )
    result["first_completion_rank"] = first_rank
    gold_pages = sorted(
        {page for group in normalized for alt in group["alternatives"] for page in alt}
    )
    ndcg_value, ndcg_details = _ndcg_with_normalized(
        ranking, normalized, gold_pages, k=ndcg_cutoff
    )
    result[f"ndcg_group@{ndcg_cutoff}"] = ndcg_value
    result["ndcg_details"] = ndcg_details
    # Diagnostic counts for analysis (not primary metrics).
    top5 = set(ranking[:5])
    result["any_gold_page_found_at_5"] = any(page in top5 for page in gold_pages)
    return result
