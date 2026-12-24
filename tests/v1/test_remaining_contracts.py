"""Remaining audit contracts: answer metrics, metadata filter, S8, Ö8, Ö12."""
from __future__ import annotations

from docbenchtr.v1.corpus import PageRecord
from docbenchtr.v1.chunking import heading_density
from docbenchtr.v1.evaluate.answers import answer_metrics, evidence_condition_table
from docbenchtr.v1.evaluate.metrics import PRIMARY_ACCESS_METRIC
from docbenchtr.v1.questions import pilot_overlap_report
from docbenchtr.v1.techniques import (
    apply_query_metadata_filter,
    extract_query_metadata_filter,
    metadata_filter_effect,
)


def test_o12_primary_metric_is_locked_to_recall_at_5():
    assert PRIMARY_ACCESS_METRIC == "recall@5"


def test_o17_all_reject_control_is_not_rewarded_as_accuracy():
    rows = [
        {"question_id": f"q{i}", "answerable": True, "verdict": "abstain", "technical_error": False}
        for i in range(10)
    ] + [
        {"question_id": f"u{i}", "answerable": False, "verdict": "abstain", "technical_error": False}
        for i in range(2)
    ]
    metrics = answer_metrics(rows)
    assert metrics["false_rejection_rate"] == 1.0
    assert metrics["correct_rejection_rate"] == 1.0
    assert metrics["primary_correct_rate"] == 0.0
    assert metrics["coverage"] == 0.0
    # Technical error is never a correct rejection.
    technical = answer_metrics([
        {"question_id": "u1", "answerable": False, "verdict": "abstain", "technical_error": True}
    ])
    assert technical["correct_rejections"] == 0
    assert technical["counts"]["technical_errors_total"] == 1


def test_o35_evidence_condition_table_separates_technical_errors():
    rows = [
        {"evidence_condition": "full", "verdict": "correct", "technical_error": False},
        {"evidence_condition": "none", "verdict": "abstain", "technical_error": False},
        {"evidence_condition": "none", "verdict": "abstain", "technical_error": True},
        {"evidence_condition": "partial", "verdict": "partial", "technical_error": False},
    ]
    table = evidence_condition_table(rows)["rows"]
    assert table["full"]["correct"] == 1
    assert table["none"]["abstain"] == 1
    assert table["none"]["technical_error"] == 1
    assert table["partial"]["partial"] == 1


def test_o24_filter_from_query_only_and_gold_elimination_measured():
    assert extract_query_metadata_filter("Başvuru süresi kaç gündür?") is None
    query_filter = extract_query_metadata_filter("Madde 5'e göre süre nedir?")
    assert query_filter == {"source": "query_only", "filters": {"article": "5"}}
    metadata = {1: {"article": "5"}, 2: {"article": "6"}, 3: {"article": "5"}}
    kept, stats = apply_query_metadata_filter([1, 2, 3], metadata, "Madde 5'e göre süre nedir?")
    assert kept == [1, 3] and stats["eliminated_pages"] == 1
    effect = metadata_filter_effect(
        candidate_pages=[1, 2, 3], page_metadata=metadata,
        query="Madde 6'ya göre süre nedir?", gold_pages=[1, 3],
    )
    assert effect["gold_eliminated"] == [1, 3]
    assert effect["gold_elimination_rate"] == 1.0


def test_s8_heading_density_definition_and_example():
    pages = [
        PageRecord("doc", 1, "MADDE 1 Başlangıç\nmetin"),
        PageRecord("doc", 2, "düz metin"),
        PageRecord("doc", 3, "BÖLÜM İKİ\nMADDE 2 Hüküm\nmetin"),
    ]
    density = heading_density(pages)
    assert density["page_count"] == 3
    assert density["heading_count"] >= 2
    assert density["heading_density"] == density["heading_count"] / 3


def test_o8_pilot_overlap_report_flags_shared_evidence_and_copies():
    pilot = [{
        "question_id": "p1", "document_id": "doc1", "question": "Süre nedir?",
        "evidence_groups": [{"id": "A", "alternatives": [[5]]}],
    }]
    new = [
        {"question_id": "n1", "document_id": "doc1", "question": "Başka soru",
         "evidence_groups": [{"id": "A", "alternatives": [[5]]}]},
        {"question_id": "n2", "document_id": "doc1", "question": "SÜRE NEDİR?",
         "evidence_groups": [{"id": "A", "alternatives": [[7]]}]},
        {"question_id": "n3", "document_id": "doc2", "question": "Başka",
         "evidence_groups": [{"id": "A", "alternatives": [[5]]}]},
        {"question_id": "n4", "document_id": "doc1", "question": "Temiz",
         "evidence_groups": [{"id": "A", "alternatives": [[9]]}]},
    ]
    report = pilot_overlap_report(pilot, new)
    flagged = {item["new_question_id"] for item in report["overlaps"]}
    assert flagged == {"n1", "n2"}
    assert all(item["action"] == "exclude_from_new_750" for item in report["overlaps"])
