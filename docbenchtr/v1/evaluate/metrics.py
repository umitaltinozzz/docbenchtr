"""Per-question scoring and multi-level aggregation (K8, Ö11-Ö12, K12)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from ..protocol import FIELD_IDS
from .evidence import score_evidence

ACCESS_METRICS = (
    "recall@1",
    "recall@5",
    "recall@10",
    "complete@5",
    "complete@10",
    "rr@10",
    "ndcg_group@10",
)
PRIMARY_ACCESS_METRIC = "recall@5"


def evaluate_question_row(
    ranked_pages: Sequence[int],
    question: Mapping[str, Any],
    *,
    status: str = "completed",
    error_reason: str | None = None,
    budget_exhausted: bool = False,
) -> dict[str, Any]:
    """Score one system × question result following the v1 error policy.

    * ``not_run`` / infrastructure exclusions return ``None`` metrics.
    * ``failed`` and zero-ranking outcomes receive zero on every access metric.
    * A valid partial ranking at budget exhaustion is scored as-is.
    * Unanswerable questions are excluded from retrieval means.
    """
    answerable = bool(question.get("answerable", True))
    base: dict[str, Any] = {
        "question_id": question["question_id"],
        "document_id": question.get("document_id"),
        "answerable": answerable,
        "status": status,
        "error_reason": error_reason,
        "budget_exhausted": bool(budget_exhausted),
        "excluded_from_retrieval": False,
    }
    if not answerable:
        base["excluded_from_retrieval"] = True
        base["metrics"] = {key: None for key in ACCESS_METRICS}
        return base
    if status == "not_run":
        base["excluded_from_retrieval"] = True
        base["metrics"] = {key: None for key in ACCESS_METRICS}
        return base
    if status == "failed":
        base["metrics"] = {key: 0.0 for key in ACCESS_METRICS}
        return base
    groups = question.get("evidence_groups") or []
    scored = score_evidence(ranked_pages, groups)
    base["metrics"] = {key: scored.get(key) for key in ACCESS_METRICS}
    base["first_completion_rank"] = scored.get("first_completion_rank")
    return base


def _mean(values: Sequence[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return sum(present) / len(present) if present else None


def aggregate_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    question_meta: Mapping[str, Mapping[str, Any]],
    document_field: Mapping[str, str],
    metric: str = PRIMARY_ACCESS_METRIC,
) -> dict[str, Any]:
    """Report question-, document- and field-equal-weighted means (K12).

    ``question_meta`` maps question_id -> {field, document_id, evidence_cluster_id}.
    Unanswerable and not-run rows are excluded before averaging.
    """
    included = [
        row for row in rows
        if not row.get("excluded_from_retrieval", False)
        and row["metrics"].get(metric) is not None
    ]
    question_values: dict[str, list[float]] = defaultdict(list)
    for row in included:
        question_values[row["question_id"]].append(float(row["metrics"][metric]))

    question_means = [
        sum(vals) / len(vals) for vals in question_values.values()
    ]
    overall_question_mean = _mean(question_means)

    by_document: dict[str, list[float]] = defaultdict(list)
    for question_id, vals in question_values.items():
        meta = question_meta.get(question_id, {})
        document_id = meta.get("document_id") or next(
            (row.get("document_id") for row in included if row["question_id"] == question_id), None
        )
        by_document[str(document_id)].extend(vals)
    doc_means = {
        document_id: sum(vals) / len(vals)
        for document_id, vals in by_document.items()
    }
    document_equal_mean = _mean(list(doc_means.values()))

    by_field_docs: dict[str, dict[str, float]] = defaultdict(dict)
    for document_id, mean_value in doc_means.items():
        field = document_field.get(document_id)
        if field is None:
            meta_doc = question_meta.get(
                next((qid for qid, vals in question_values.items()
                      if next(row.get("document_id") for row in included if row["question_id"] == qid) == document_id), ""),
                {},
            )
            field = meta_doc.get("field")
        field = field or "unknown"
        by_field_docs[field][document_id] = mean_value
    field_means = {
        field: sum(docs.values()) / len(docs)
        for field, docs in by_field_docs.items()
    }
    field_equal_mean = _mean(list(field_means.values()))

    # Per-field question mean as an additional descriptive view.
    by_field_questions: dict[str, list[float]] = defaultdict(list)
    for question_id, vals in question_values.items():
        field = question_meta.get(question_id, {}).get("field")
        if field is None:
            document_id = next(
                row.get("document_id") for row in included if row["question_id"] == question_id
            )
            field = document_field.get(str(document_id), "unknown")
        by_field_questions[field].extend(vals)
    field_question_means = {
        field: sum(vals) / len(vals) for field, vals in by_field_questions.items()
    }

    return {
        "metric": metric,
        "definitions": {
            "question_mean": "equal weight per answerable included question",
            "document_equal_mean": "mean of per-document question means",
            "field_equal_mean": "mean of per-field document-equal means (five fields equal)",
            "field_question_mean": "question mean inside each field",
        },
        "question_mean": overall_question_mean,
        "document_equal_mean": document_equal_mean,
        "field_equal_mean": field_equal_mean,
        "field_question_means": field_question_means,
        "document_means": doc_means,
        "field_means": field_means,
        "counts": {
            "included_rows": len(included),
            "questions": len(question_values),
            "documents": len(doc_means),
            "fields": len(field_means),
        },
        "field_order": (
            [field for field in FIELD_IDS if field in field_means]
            + sorted(field for field in field_means if field not in FIELD_IDS)
        ),
    }
