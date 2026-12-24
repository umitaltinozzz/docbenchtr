"""v1 evaluation metrics, evidence groups and statistics."""
from .evidence import (
    completion_rank_for_group,
    ndcg_group_at_k,
    normalize_evidence_groups,
    score_evidence,
    standard_binary_ndcg,
)
from .metrics import aggregate_scores, evaluate_question_row
from .stats import (
    document_sign_flip_test,
    exact_sign_test,
    hierarchical_paired_bootstrap,
    holm_adjust,
    independent_binary_power_n,
    leave_one_document_out,
    paired_sign_summary,
    simulate_power_from_dev_diffs,
)

__all__ = [
    "completion_rank_for_group",
    "ndcg_group_at_k",
    "normalize_evidence_groups",
    "score_evidence",
    "standard_binary_ndcg",
    "aggregate_scores",
    "evaluate_question_row",
    "document_sign_flip_test",
    "exact_sign_test",
    "hierarchical_paired_bootstrap",
    "holm_adjust",
    "independent_binary_power_n",
    "leave_one_document_out",
    "paired_sign_summary",
    "simulate_power_from_dev_diffs",
]
