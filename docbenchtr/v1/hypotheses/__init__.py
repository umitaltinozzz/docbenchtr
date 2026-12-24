"""Hypothesis metadata and analysis for the seven Nov-2026 midterm hypotheses."""
from .metadata import (
    DOCUMENT_FEATURES_VERSION,
    QUESTION_METADATA_VERSION,
    compute_document_features,
    derive_question_metadata,
    enrich_question_record,
)
from .analysis import (
    DECISION_THRESHOLDS,
    analyze_all_hypotheses,
    analyze_h1,
    analyze_h2,
    analyze_h3,
    analyze_h4,
    analyze_h5,
    analyze_h6,
    analyze_h7,
    apply_global_holm,
)

__all__ = [
    "DOCUMENT_FEATURES_VERSION",
    "QUESTION_METADATA_VERSION",
    "compute_document_features",
    "derive_question_metadata",
    "enrich_question_record",
    "DECISION_THRESHOLDS",
    "analyze_all_hypotheses",
    "analyze_h1",
    "analyze_h2",
    "analyze_h3",
    "analyze_h4",
    "analyze_h5",
    "analyze_h6",
    "analyze_h7",
    "apply_global_holm",
]
