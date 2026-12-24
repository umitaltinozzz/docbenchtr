"""Quotas, linked-cluster splits, human audit and stability sampling (Ö5, Ö7, Ö9, Ö16)."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Callable, Mapping, Sequence

from ..protocol import (
    HUMAN_AUDIT_PER_FIELD,
    HUMAN_AUDIT_STRATA,
    QUESTIONS_PER_FIELD,
    STABILITY_SUBSET_PER_FIELD,
    SUBSEEDS,
)


def _hash_key(seed: int, *parts: str) -> str:
    return hashlib.sha256(
        (str(seed) + "|" + "|".join(parts)).encode("utf-8")
    ).hexdigest()


def allocate_sqrt_quotas(
    doc_page_counts: Mapping[str, int],
    total: int = QUESTIONS_PER_FIELD,
) -> dict[str, int]:
    """Allocate ``total`` questions proportional to sqrt(page count).

    Uses floor + largest remainder; ties break by document id.
    """
    if total <= 0:
        return {doc: 0 for doc in doc_page_counts}
    if not doc_page_counts:
        raise ValueError("doc_page_counts is empty")
    for doc, pages in doc_page_counts.items():
        if not isinstance(pages, int) or pages < 1:
            raise ValueError(f"Invalid page count for {doc}: {pages}")
    weights = {doc: math.sqrt(pages) for doc, pages in doc_page_counts.items()}
    weight_sum = sum(weights.values())
    raw = {doc: total * weight / weight_sum for doc, weight in weights.items()}
    floors = {doc: int(math.floor(value)) for doc, value in raw.items()}
    remaining = total - sum(floors.values())
    order = sorted(
        doc_page_counts,
        key=lambda doc: (-(raw[doc] - floors[doc]), doc),
    )
    for doc in order[:remaining]:
        floors[doc] += 1
    return floors


def redistribute_quota(
    quotas: Mapping[str, int],
    missing: Mapping[str, int],
    capacities: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Redistribute quota from documents with insufficient unique evidence.

    ``missing`` maps doc -> amount that cannot be supplied.  Remaining quota is
    reassigned round-robin to other documents in the same field/list, bounded
    by optional capacities.  Returns the new quotas and records nothing hidden.
    """
    new = dict(quotas)
    deficit = 0
    for doc, amount in missing.items():
        if amount > 0:
            remove = min(new.get(doc, 0), int(amount))
            new[doc] = new.get(doc, 0) - remove
            deficit += remove
    if deficit == 0:
        return new
    docs = sorted(
        doc for doc in new
        if not (int(missing.get(doc, 0)) > 0)
    )
    while deficit > 0:
        progressed = False
        for doc in docs:
            if deficit == 0:
                break
            cap = capacities.get(doc) if capacities is not None else None
            if cap is not None and new[doc] >= cap:
                continue
            new[doc] += 1
            deficit -= 1
            progressed = True
        if not progressed:
            break
    return new


def build_evidence_clusters(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Union linked records sharing evidence keys or explicit ``link_keys``.

    Unanswerable records (empty evidence) are not merged merely because they
    share an empty evidence list.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    key_to_qid: dict[str, str] = {}
    for record in records:
        qid = str(record["question_id"])
        find(qid)
        if not record.get("answerable", True):
            continue
        keys: set[str] = set()
        for key in record.get("link_keys", []) or []:
            keys.add(f"link:{key}")
        for group in record.get("evidence_groups") or []:
            for alternative in group.get("alternatives") or []:
                canonical = ",".join(str(p) for p in sorted(set(int(x) for x in alternative)))
                keys.add(f"evidence:{record['document_id']}:{canonical}")
        for span in record.get("evidence_spans") or []:
            quote = " ".join(str(span.get("quote", "")).lower().split())
            if len(quote) >= 25:
                keys.add(f"quote:{record['document_id']}:{quote[:160]}")
        for key in keys:
            if key in key_to_qid:
                union(key_to_qid[key], qid)
            else:
                key_to_qid[key] = qid
    groups: dict[str, list[str]] = defaultdict(list)
    for record in records:
        qid = str(record["question_id"])
        groups[find(qid)].append(qid)
    cluster_of: dict[str, str] = {}
    cluster_records = {}
    for index, (root, members) in enumerate(
        sorted(groups.items(), key=lambda item: sorted(item[1])[0]), start=1
    ):
        cluster_id = f"cluster_{index:04d}"
        cluster_records[cluster_id] = sorted(members)
        for qid in members:
            cluster_of[qid] = cluster_id
    return {"cluster_of": cluster_of, "clusters": cluster_records}


def pilot_overlap_report(
    pilot_questions: Sequence[Mapping[str, Any]],
    new_questions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Detect same-evidence and near-copy overlap with the 36 pilot items (Ö8)."""
    from .filters import normalize_turkish

    def pages_of(record: Mapping[str, Any]) -> set[int]:
        return {
            int(page)
            for group in record.get("evidence_groups") or []
            for alternative in group.get("alternatives") or []
            for page in alternative
        }

    overlaps = []
    new_index = {}
    for record in new_questions:
        doc = str(record.get("document_id"))
        for page in pages_of(record):
            new_index.setdefault((doc, page), []).append(str(record.get("question_id")))
    pilot_texts = {
        (str(record.get("document_id")), normalize_turkish(str(record.get("question", ""))))
        for record in pilot_questions
    }
    for record in new_questions:
        doc = str(record.get("document_id"))
        new_pages = pages_of(record)
        for pilot in pilot_questions:
            pilot_pages = pages_of(pilot)
            shared = sorted(new_pages & pilot_pages) if str(pilot.get("document_id")) == doc else []
            same_text = (
                doc,
                normalize_turkish(str(record.get("question", ""))),
            ) in pilot_texts
            if shared or same_text:
                overlaps.append({
                    "new_question_id": record.get("question_id"),
                    "pilot_question_id": pilot.get("question_id"),
                    "document_id": doc,
                    "shared_evidence_pages": shared,
                    "normalized_question_identical": same_text,
                    "action": "exclude_from_new_750",
                })
    return {
        "overlap_count": len(overlaps),
        "overlaps": overlaps,
        "pilot_question_count": len(pilot_questions),
        "new_question_count": len(new_questions),
        "rule": "same document + shared evidence page or identical normalized question text",
    }


def split_clusters_dev_test(
    records: Sequence[Mapping[str, Any]],
    clusters: Mapping[str, Any],
    *,
    dev_ratio: float = 0.10,
    seed: int | None = None,
    field_of_record: Callable[[Mapping[str, Any]], str] | None = None,
    type_of_record: Callable[[Mapping[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Keep each linked evidence cluster whole while targeting dev/test quotas."""
    seed = SUBSEEDS["split"] if seed is None else seed
    cluster_of = clusters["cluster_of"]
    by_qid = {str(r["question_id"]): r for r in records}
    field_fn = field_of_record or (lambda r: str(r.get("field", r.get("document_id", "unknown"))))
    type_fn = type_of_record or (lambda r: str(r.get("question_type", "unknown")))
    field_totals: dict[str, int] = defaultdict(int)
    for record in records:
        field_totals[field_fn(record)] += 1
    field_targets = {
        field: int(round(total * dev_ratio)) for field, total in field_totals.items()
    }
    field_dev: dict[str, int] = defaultdict(int)
    split_of: dict[str, str] = {}
    # Order clusters deterministically within each field by hash.
    cluster_field: dict[str, str] = {}
    cluster_size: dict[str, int] = {}
    cluster_members: dict[str, list[str]] = defaultdict(list)
    for qid, cluster_id in cluster_of.items():
        record = by_qid[qid]
        field = field_fn(record)
        if cluster_id in cluster_field and cluster_field[cluster_id] != field:
            raise ValueError(
                f"Cluster {cluster_id} spans multiple fields; linked evidence must stay in one field"
            )
        cluster_field[cluster_id] = field
        cluster_members[cluster_id].append(qid)
        cluster_size[cluster_id] = len(cluster_members[cluster_id])
    # Stable deterministic order per field using hash.
    for field in sorted(field_totals):
        field_clusters = sorted(
            [cid for cid, f in cluster_field.items() if f == field],
            key=lambda cid: _hash_key(seed, field, cid),
        )
        target = field_targets[field]
        for cluster_id in field_clusters:
            members = cluster_members[cluster_id]
            size = len(members)
            if field_dev[field] + size <= target and field_dev[field] < target:
                assignment = "dev"
                field_dev[field] += size
            else:
                assignment = "test"
            for qid in members:
                split_of[qid] = assignment
        # If the target was missed only because of whole-cluster constraint, keep integrity.
    # Validate cluster purity.
    for cluster_id, members in cluster_members.items():
        assigned = {split_of[qid] for qid in members}
        if len(assigned) != 1:
            raise AssertionError(f"Cluster {cluster_id} split across sets")
    dev_count = sum(1 for v in split_of.values() if v == "dev")
    test_count = sum(1 for v in split_of.values() if v == "test")
    field_stats: dict[str, dict[str, int]] = {}
    for field in sorted(field_totals):
        field_stats[field] = {
            "total": field_totals[field],
            "dev": sum(1 for qid, sp in split_of.items() if sp == "dev" and field_fn(by_qid[qid]) == field),
            "test": sum(1 for qid, sp in split_of.items() if sp == "test" and field_fn(by_qid[qid]) == field),
            "dev_target": field_targets[field],
        }
    type_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"dev": 0, "test": 0})
    for qid, sp in split_of.items():
        type_counts[type_fn(by_qid[qid])][sp] += 1
    return {
        "split_of": split_of,
        "dev_count": dev_count,
        "test_count": test_count,
        "field_stats": field_stats,
        "type_stats": dict(type_counts),
        "cluster_count": len(cluster_members),
        "seed": seed,
        "dev_ratio": dev_ratio,
        "cluster_overlap": 0,
    }


def _audit_stratum(record: Mapping[str, Any]) -> str:
    """First satisfied stratum in order; earlier strata take precedence."""
    if not record.get("answerable", True) or record.get("question_type") == "unanswerable":
        return "unanswerable"
    tags = set(record.get("tags") or [])
    if (
        record.get("question_type") == "table_visual"
        or bool(tags & {"requires_visual", "figure", "ocr"})
        or record.get("scanned_evidence")
    ):
        return "visual_or_scanned"
    if record.get("annotation_disagreement"):
        return "disagreement"
    decision = record.get("final_decision") or record.get("decision")
    if decision == "reject":
        return "rejected_remaining"
    if decision in ("accept", "edit"):
        return "accepted_remaining"
    return "unreviewed"


def select_human_audit(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Select 100 stratified, non-overlapping audit items (Ö9, KILAVUZ §6.2)."""
    seed = SUBSEEDS["human_audit"] if seed is None else seed
    strata_order = [name for name, _ in HUMAN_AUDIT_STRATA]
    targets = dict(HUMAN_AUDIT_STRATA)
    by_field: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_field[str(record.get("field", "unknown"))].append(record)
    selected: list[dict[str, Any]] = []
    strata_records: list[dict[str, Any]] = []
    for field in sorted(by_field):
        pool = by_field[field]
        # Assign every record to its first satisfied stratum; never allow it to move later.
        buckets: dict[str, list[Mapping[str, Any]]] = {name: [] for name in strata_order}
        for record in pool:
            stratum = _audit_stratum(record)
            if stratum not in buckets:
                continue
            buckets[stratum].append(record)
        picked_ids: set[str] = set()
        field_selected: list[str] = []
        stratum_info: dict[str, dict[str, Any]] = {}
        shortfall = 0
        for stratum in strata_order:
            members = sorted(
                buckets[stratum], key=lambda r: _hash_key(seed, field, stratum, str(r["question_id"]))
            )
            target = targets[stratum]
            take = min(target, len(members))
            chosen = members[:take]
            shortfall += target - take
            stratum_info[stratum] = {
                "population_size": len(members),
                "target": target,
                "sampled_count": take,
                "inclusion_probability": (take / len(members)) if members else None,
                "weight": (len(members) / take) if take else None,
                "sampled_ids": [str(r["question_id"]) for r in chosen],
                "deficit": target - take,
            }
            for record in chosen:
                picked_ids.add(str(record["question_id"]))
                field_selected.append(str(record["question_id"]))
                selected.append({
                    "question_id": record["question_id"],
                    "field": field,
                    "stratum": stratum,
                    "seed": seed,
                    "inclusion_probability": (
                        take / len(members) if members else None
                    ),
                    "weight": (len(members) / take) if take else None,
                })
        # Redistribute shortfall within the same field from unused records in other strata.
        if shortfall > 0:
            unused = [
                record for record in pool
                if str(record["question_id"]) not in picked_ids
            ]
            unused.sort(
                key=lambda r: _hash_key(seed, field, "redistribution", str(r["question_id"]))
            )
            extra = unused[:shortfall]
            for record in extra:
                stratum = _audit_stratum(record)
                if stratum in stratum_info:
                    stratum_info[stratum]["sampled_count"] += 1
                    stratum_info[stratum]["redistributed_in"] = stratum_info[stratum].get("redistributed_in", 0) + 1
                    stratum_info[stratum]["sampled_ids"].append(str(record["question_id"]))
                    population = stratum_info[stratum]["population_size"]
                    count = stratum_info[stratum]["sampled_count"]
                    stratum_info[stratum]["inclusion_probability"] = count / population if population else None
                    stratum_info[stratum]["weight"] = population / count if count else None
                picked_ids.add(str(record["question_id"]))
                field_selected.append(str(record["question_id"]))
                selected.append({
                    "question_id": record["question_id"],
                    "field": field,
                    "stratum": stratum,
                    "seed": seed,
                    "inclusion_probability": (
                        stratum_info[stratum]["inclusion_probability"] if stratum in stratum_info else None
                    ),
                    "weight": stratum_info[stratum]["weight"] if stratum in stratum_info else None,
                    "redistributed": True,
                })
            shortfall -= len(extra)
            stratum_info["_meta"] = {"remaining_shortfall": shortfall}
            # Use the realized stratum size for every draw, including earlier picks.
            for item in selected[-len(field_selected):] if field_selected else ():
                info = stratum_info.get(item["stratum"])
                if info is not None:
                    item["weight"] = info["weight"]
                    item["inclusion_probability"] = info["inclusion_probability"]
        strata_records.append({
            "field": field,
            "pool_size": len(pool),
            "selected_count": len(field_selected),
            "target": HUMAN_AUDIT_PER_FIELD,
            "shortfall": max(0, HUMAN_AUDIT_PER_FIELD - len(field_selected)),
            "strata": stratum_info,
            "seed": seed,
        })
    return {
        "seed": seed,
        "selected": selected,
        "selected_ids": [item["question_id"] for item in selected],
        "total_selected": len(selected),
        "target_total": 100,
        "fields": strata_records,
        "note": "Human decisions are required; selection alone is not a completed audit.",
    }


def weighted_error_rate(
    stratum_stats: Sequence[Mapping[str, Any]],
    errors_by_stratum: Mapping[str, int],
    *,
    total_population: int | None = None,
) -> dict[str, Any]:
    """Population-weighted error rate with sampling weights (Ö9).

    Each stratum contributes ``(N_h / N_total) * (e_h / n_h)``.  Strata with
    zero sampled items are reported as unestimated instead of silently dropped.
    """
    if total_population is None:
        total_population = sum(int(s["population_size"]) for s in stratum_stats)
    if total_population <= 0:
        raise ValueError("total_population must be positive")
    contributions = {}
    weighted = 0.0
    unestimated = []
    for stat in stratum_stats:
        key = str(stat.get("stratum") or stat.get("id"))
        population = int(stat["population_size"])
        sampled = int(stat["sampled_count"])
        if sampled == 0 or population == 0:
            unestimated.append(key)
            contributions[key] = 0.0
            continue
        rate = int(errors_by_stratum.get(key, 0)) / sampled
        contribution = (population / total_population) * rate
        contributions[key] = contribution
        weighted += contribution
    return {
        "weighted_error_rate": weighted if not unestimated else weighted,
        "unestimated_strata": unestimated,
        "contributions": contributions,
        "total_population": total_population,
    }


def _length_bucket(question: str) -> str:
    length = len((question or "").split())
    if length < 8:
        return "short"
    if length <= 18:
        return "medium"
    return "long"


def select_stability_subset(
    test_questions: Sequence[Mapping[str, Any]],
    *,
    per_field: int = STABILITY_SUBSET_PER_FIELD,
    seed: int | None = None,
) -> dict[str, Any]:
    """Select 100 test items balanced by field, type and question length (Ö16)."""
    seed = SUBSEEDS["stability"] if seed is None else seed
    by_field: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for q in test_questions:
        if q.get("answerable", True):
            by_field[str(q.get("field", "unknown"))].append(q)
    chosen: list[dict[str, Any]] = []
    strata_log = []
    for field in sorted(by_field):
        pool = by_field[field]
        # Buckets by (type, length bucket), cycle deterministically to balance.
        buckets: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for q in pool:
            key = (str(q.get("question_type")), _length_bucket(str(q.get("question", ""))))
            buckets[key].append(q)
        for key in buckets:
            buckets[key].sort(key=lambda q: _hash_key(seed, field, key[0], key[1], str(q["question_id"])))
        selected_ids: list[str] = []
        keys = sorted(buckets)
        positions = {key: 0 for key in keys}
        while len(selected_ids) < min(per_field, len(pool)):
            progressed = False
            for key in keys:
                if len(selected_ids) >= min(per_field, len(pool)):
                    break
                if positions[key] < len(buckets[key]):
                    q = buckets[key][positions[key]]
                    positions[key] += 1
                    selected_ids.append(str(q["question_id"]))
                    chosen.append({
                        "question_id": q["question_id"],
                        "field": field,
                        "question_type": key[0],
                        "length_bucket": key[1],
                        "seed": seed,
                    })
                    progressed = True
            if not progressed:
                break
        strata_log.append({
            "field": field,
            "pool_size": len(pool),
            "selected": len(selected_ids),
            "target": per_field,
            "shortfall": max(0, per_field - len(selected_ids)),
        })
    return {
        "seed": seed,
        "selected": chosen,
        "selected_ids": [item["question_id"] for item in chosen],
        "total_selected": len(chosen),
        "fields": strata_log,
    }
