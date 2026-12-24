"""Inter-annotator agreement before adjudication (Ö10, KILAVUZ §6.1)."""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence


def cohen_kappa(
    labels_a: Sequence[str],
    labels_b: Sequence[str],
    *,
    categories: Sequence[str] | None = None,
) -> dict[str, Any]:
    if len(labels_a) != len(labels_b):
        raise ValueError("Label sequences must have equal length")
    n = len(labels_a)
    if n == 0:
        return {
            "kappa": None,
            "reason": "no_common_items",
            "n": 0,
            "observed_agreement": None,
            "expected_agreement": None,
            "confusion": {},
        }
    cats = list(categories) if categories else sorted(set(labels_a) | set(labels_b))
    confusion: dict[str, dict[str, int]] = {c: {d: 0 for d in cats} for c in cats}
    for a, b in zip(labels_a, labels_b):
        confusion.setdefault(a, {}).setdefault(b, 0)
        confusion[a][b] = confusion[a].get(b, 0) + 1
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    expected = sum((count_a[c] / n) * (count_b[c] / n) for c in cats)
    if abs(1.0 - expected) < 1e-12:
        return {
            "kappa": None,
            "reason": "constant_class_expected_agreement_one",
            "n": n,
            "observed_agreement": observed,
            "expected_agreement": expected,
            "confusion": confusion,
        }
    kappa = (observed - expected) / (1.0 - expected)
    return {
        "kappa": kappa,
        "reason": None,
        "n": n,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "confusion": confusion,
    }


def _page_set(record: Mapping[str, Any]) -> set[int]:
    pages: set[int] = set()
    for group in record.get("evidence_groups") or []:
        for alternative in group.get("alternatives") or []:
            pages.update(int(p) for p in alternative)
    return pages


def _canonical_structure(record: Mapping[str, Any]) -> tuple[Any, ...]:
    groups = []
    for group in record.get("evidence_groups") or []:
        alternatives = []
        for alternative in group.get("alternatives") or []:
            alternatives.append(tuple(sorted(set(int(p) for p in alternative))))
        groups.append(tuple(sorted(set(alternatives))))
    # Distinct mandatory claims can have identical supporting pages.
    return tuple(sorted(groups))


def agreement_report(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute decision/type kappa, page overlap and evidence-structure agreement.

    Only locked first-round records are included; a missing unlock is counted
    and excluded rather than treated as agreement.
    """
    paired = []
    unlocked = 0
    for record in records:
        annotations = record.get("annotations") or {}
        b = annotations.get("B")
        c = annotations.get("C")
        if not b or not c or not b.get("locked") or not c.get("locked"):
            unlocked += 1
            continue
        paired.append((record, b, c))
    three_class = cohen_kappa(
        [str(b.get("decision")) for _, b, _ in paired],
        [str(c.get("decision")) for _, _, c in paired],
        categories=["accept", "edit", "reject"],
    )
    binary = cohen_kappa(
        ["reject" if b.get("decision") == "reject" else "accept_or_edit" for _, b, _ in paired],
        ["reject" if c.get("decision") == "reject" else "accept_or_edit" for _, _, c in paired],
        categories=["accept_or_edit", "reject"],
    )
    typed = [
        (b.get("question_type"), c.get("question_type"))
        for _, b, c in paired
        if b.get("question_type") is not None and c.get("question_type") is not None
    ]
    type_kappa = cohen_kappa(
        [a for a, _ in typed], [b for _, b in typed]
    )
    both_answerable = [
        (record, b, c) for record, b, c in paired
        if b.get("answerable") is not False and c.get("answerable") is not False
    ]
    exact_matches = 0
    jaccard_values = []
    nonempty_pairs = 0
    for record, b, c in both_answerable:
        set_b = _page_set(b if b.get("evidence_groups") else record)
        set_c = _page_set(c if c.get("evidence_groups") else record)
        if not set_b and not set_c:
            continue
        nonempty_pairs += 1
        if set_b == set_c:
            exact_matches += 1
        union = set_b | set_c
        jaccard_values.append(len(set_b & set_c) / len(union) if union else None)
    valid_jaccard = [v for v in jaccard_values if v is not None]
    structure_pairs = 0
    structure_exact = 0
    for record, b, c in both_answerable:
        groups_b = b.get("evidence_groups") or record.get("evidence_groups") or []
        groups_c = c.get("evidence_groups") or record.get("evidence_groups") or []
        if not groups_b and not groups_c:
            continue
        structure_pairs += 1
        if _canonical_structure({"evidence_groups": groups_b}) == _canonical_structure(
            {"evidence_groups": groups_c}
        ):
            structure_exact += 1
    return {
        "paired_records": len(paired),
        "unlocked_or_missing_excluded": unlocked,
        "decision_three_class": three_class,
        "decision_binary": binary,
        "type_kappa": type_kappa,
        "type_kappa_n": len(typed),
        "page_exact_match": {
            "n_nonempty_pairs": nonempty_pairs,
            "matches": exact_matches,
            "rate": exact_matches / nonempty_pairs if nonempty_pairs else None,
            "note": "pairs where both page sets are empty are excluded",
        },
        "page_jaccard": {
            "n": len(valid_jaccard),
            "mean": sum(valid_jaccard) / len(valid_jaccard) if valid_jaccard else None,
            "values": valid_jaccard,
        },
        "evidence_structure_exact": {
            "n": structure_pairs,
            "matches": structure_exact,
            "rate": structure_exact / structure_pairs if structure_pairs else None,
            "note": "group order, alternative order and local ids are ignored",
        },
        "kappa_threshold": 0.70,
        "recalibration_required": (
            (three_class["kappa"] is not None and three_class["kappa"] < 0.70)
            or (binary["kappa"] is not None and binary["kappa"] < 0.70)
        ),
    }
