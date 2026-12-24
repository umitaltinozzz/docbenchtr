"""Nov-2026 midterm hypothesis metadata and analysis contracts (H1-H7)."""
from __future__ import annotations

from pathlib import Path

import pytest

from docbenchtr.v1.hypotheses import (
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
    compute_document_features,
    derive_question_metadata,
    enrich_question_record,
)
from docbenchtr.v1.hypotheses.metadata import (
    QUESTION_METADATA_VERSION,
    WEAK_HEADING_COVERAGE,
)
from docbenchtr.v1.questions.schema import new_question_record, validate_question


def test_question_metadata_flags_dates_names_article_and_groups():
    base = {
        "question": "Türkiye'de 15 Mayıs 2020 tarihinde 6698 sayılı Kanun'un 5. maddesi neyi düzenler?",
        "question_type": "direct_fact",
        "tags": ["control_direct_location"],
        "answerable": True,
        "evidence_groups": [{"id": "A", "alternatives": [[1]]}],
        "evidence_spans": [{"group_id": "A", "alternative_index": 0, "page": 1, "quote": "5 inci madde"}],
    }
    meta = derive_question_metadata(base)
    assert meta["metadata_version"] == QUESTION_METADATA_VERSION
    assert meta["has_date"] is True and any("2020" in term for term in meta["date_terms"])
    assert meta["has_proper_name"] is True
    assert meta["has_article_number"] is True
    assert meta["evaluation_group"] == "control_direct_location"
    no_control = derive_question_metadata({**base, "tags": []})
    assert no_control["evaluation_group"] == "main_rejected_direct_location"


def test_question_metadata_paraphrase_and_multi_step():
    record = {
        "question": "Başvuru için tanınan yasal süre kaç gündür?",
        "question_type": "cross_section",
        "tags": [],
        "answerable": True,
        "evidence_groups": [
            {"id": "A", "alternatives": [[1]]},
            {"id": "B", "alternatives": [[2]]},
        ],
        "evidence_spans": [
            {"group_id": "A", "alternative_index": 0, "page": 1, "quote": "15 gün"},
            {"group_id": "B", "alternative_index": 0, "page": 2, "quote": "istisna"},
        ],
    }
    meta = derive_question_metadata(record)
    assert meta["requires_multi_step"] is True and meta["reasoning_steps"] >= 2
    assert meta["evaluation_group"] == "main"
    assert meta["has_article_number"] is False
    strong = derive_question_metadata(
        {**record, "question": "Müracaat mühleti ne kadardır?", "question_type": "paraphrase"},
        evidence_text="başvuru süresi on beş gündür yazılı olarak bildirilir",
    )
    assert strong["paraphrase_level"] in (0, 1, 2)
    undefined = derive_question_metadata(
        {**record, "question": "Müracaat mühleti ne kadardır?"}, evidence_text=""
    )
    assert undefined["paraphrase_level"] is None
    assert "undefined" in undefined["paraphrase_level_reason"]


def test_document_features_weak_strong_and_structural_complexity():
    strong_pages = [
        "BİRİNCİ BÖLÜM\nGenel Hükümler\nMADDE 1 Amaç\n" + "metin " * 30,
        "İKİNCİ BÖLÜM\nMADDE 2 Kapsam\n" + "metin " * 30,
    ] * 30
    strong = compute_document_features("strong_doc", strong_pages)
    assert strong["heading_quality_class"] == "strong"
    assert strong["heading_coverage"] > 0.8
    weak_pages = ["düz metin satırı burada devam ediyor " * 20] * 10
    weak = compute_document_features("weak_doc", weak_pages)
    assert weak["heading_quality_class"] == "weak"
    assert weak["heading_coverage"] < WEAK_HEADING_COVERAGE
    complex_pages = [
        "Tablo 1 2020 2021 2022 2023\n"
        "Kalem 10,5 20,4 30,3 40,2\nDeğer 5 10 15 20\nOran 1 2 3 4\n"
        "Formül: x = √(a + b) = 12,5\n" + "metin " * 20
    ] * 20
    complex_features = compute_document_features("complex_doc", complex_pages)
    assert complex_features["table_like_ratio"] > 0
    assert complex_features["formula_like_ratio"] > 0
    assert complex_features["structural_complexity_class"] in ("low", "medium", "high")
    assert strong["length_bucket"] == "50-200"
    assert complex_features["pdf_page_count"] == 20


def test_retroactive_enrichment_preserves_record_fields_and_validates():
    record = {
        "question_id": "q12345678",
        "document_id": "doc1",
        "original_question": "Türkiye'de 2022 yılında uygulama nasıldı?",
        "question": "Türkiye'de 2022 yılında uygulama nasıldı?",
        "edit_history": [],
        "generator_model": "openai:gpt",
        "generator_revision": "rev",
        "prompt_hash": "h",
        "seed": 1,
        "guide_version": "0.2",
        "answerable": True,
        "question_type": "direct_fact",
        "difficulty": 1,
        "difficulty_reason": "tek bilgi",
        "evidence_groups": [{"id": "A", "alternatives": [[1]]}],
        "required_claims": [{"group_id": "A", "text": "x"}],
        "reference_answer": "x",
        "evidence_spans": [{"group_id": "A", "alternative_index": 0, "page": 1, "quote": "y"}],
        "negative_evidence_pages": [],
        "unanswerable_reason": None,
        "annotations": {},
        "adjudication": None,
        "human_audit": None,
        "origin": "model_generated",
        "tags": [],
        "split": "unassigned",
    }
    enriched = enrich_question_record(record, source="retroactive_auto_v1")
    assert enriched["original_question"] == record["original_question"]
    assert enriched["evidence_spans"] == record["evidence_spans"]
    assert enriched["metadata"]["source"] == "retroactive_auto_v1"
    assert enriched["metadata"]["has_date"] is True
    assert enriched["metadata"]["has_proper_name"] is True
    assert enriched["evaluation_group"] == "main"
    errors = validate_question(enriched)
    assert errors == []


def _meta(qid, doc, field="F1", qtype="direct_fact", **kwargs):
    metadata = {
        "has_proper_name": kwargs.pop("proper", False),
        "has_date": kwargs.pop("date", False),
        "has_article_number": kwargs.pop("article", False),
        "paraphrase_level": kwargs.pop("plevel", 0),
        "requires_multi_step": kwargs.pop("multi", False),
    }
    doc_features = kwargs.pop("doc_features", {"pdf_page_count": 100, "length_bucket": "50-200",
                                                "heading_quality_class": "medium", "scan_like_ratio": 0.0})
    return {
        "question_id": qid, "document_id": doc, "field": field, "question_type": qtype,
        "answerable": True, "evaluation_group": kwargs.pop("evaluation_group", "main"),
        "metadata": metadata, "document_features": doc_features,
    }


def _scores_from(meta, fn):
    return {qid: fn(qid, m) for qid, m in meta.items()}


def test_h1_h2_h3_synthetic_decisions():
    meta = {}
    scores = {sid: {} for sid in ("1", "2", "4", "5")}
    for i in range(24):
        qid = f"q{i:08d}"
        meta[qid] = _meta(qid, f"D{i % 4}", qtype="paraphrase", plevel=2, proper=(i < 12), date=(i % 2 == 0))
        scores["4"][qid] = 0.9
        scores["1"][qid] = 0.5
        scores["2"][qid] = 0.5
        scores["5"][qid] = 0.5
    # article control group, separate from main
    for i in range(5):
        qid = f"qa{i:07d}"
        meta[qid] = _meta(qid, f"D{i % 4}", qtype="direct_fact", proper=True, article=True,
                          evaluation_group="control_direct_location")
        scores["1"][qid] = 0.7
        scores["5"][qid] = 0.7
        scores["4"][qid] = 0.6
    h1 = analyze_h1(scores=scores, question_meta=meta, resamples=100)
    assert h1["tests"]["primary_paraphrase"]["n"] == 24
    assert h1["decision"]["status"] in ("supported", "inconclusive")
    h2 = analyze_h2(scores=scores, question_meta=meta, resamples=100)
    assert h2["subsets"]["article_control_n"] == 5
    assert h2["article_control_separate"]["evaluation_group"] == "control_direct_location"
    assert h2["article_control_separate"]["decision"]["status"] == "insufficient_data"
    assert h2["decisions"]["primary_proper_or_date_vs_hybrid"]["status"] == "supported"
    h3 = analyze_h3(scores=scores, question_meta=meta, resamples=100)
    assert h3["status"] in ("supported", "inconclusive", "contradicted", "insufficient_data")


def test_h4_h5_do_not_assume_pageindex_advantage():
    meta = {}
    scores = {sid: {} for sid in ("5", "10", "11", "12")}
    for i in range(15):
        qid = f"ql{i:07d}"
        meta[qid] = _meta(qid, f"DL{i % 12}", qtype="direct_fact",
                          doc_features={"pdf_page_count": 300, "length_bucket": ">200",
                                        "heading_quality_class": "strong", "scan_like_ratio": 0.0})
        for sid in scores:
            scores[sid][qid] = 0.9 if sid in ("11",) else 0.5
    for i in range(15):
        qid = f"qc{i:07d}"
        meta[qid] = _meta(qid, f"DC{i % 12}", qtype="cross_section", multi=True)
        for sid in scores:
            scores[sid][qid] = 0.9 if sid in ("11",) else 0.5
    h4 = analyze_h4(scores=scores, question_meta=meta, resamples=400)
    assert h4["subsets"]["long_documents"] == 15
    assert h4["subsets"]["cross_section_or_multi_step"] == 15
    assert h4["status"] == "supported"
    # H5: accuracy is tested, not assumed; missing resource data is pending.
    scores_low = {k: dict(v) for k, v in scores.items()}
    for qid in meta:
        scores_low["11"][qid] = 0.4
    h5_no_gain = analyze_h5(scores=scores_low, question_meta=meta, resamples=100)
    assert h5_no_gain["accuracy_gain_assumed"] is False
    assert h5_no_gain["status"] in ("not_supported_premise_missing", "inconclusive", "insufficient_data",
                                    "pending_measurement")
    latency = {"11": {q: 100.0 for q in meta}, "5": {q: 10.0 for q in meta}}
    cost = {"11": {q: 0.05 for q in meta}, "5": {q: 0.01 for q in meta}}
    h5_gain = analyze_h5(scores=scores, question_meta=meta, latency_ms=latency,
                         cost_usd_per_query=cost, resamples=100)
    assert h5_gain["status"] == "supported"
    h5_pending = analyze_h5(scores=scores, question_meta=meta, resamples=100)
    assert h5_pending["status"] == "pending_measurement"


def test_h6_association_only_and_h7_heading_quality():
    meta = {}
    scores = {"11": {}, "5": {}}
    outcomes = {}
    correctness_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    for i in range(30):
        qid = f"q{i:08d}"
        meta[qid] = _meta(qid, f"D{i % 6}", qtype="direct_fact")
        score = correctness_values[i % len(correctness_values)]
        scores["11"][qid] = score
        outcomes.setdefault("11", {})[qid] = {
            "verdict": "correct" if score >= 0.75 else "partial" if score >= 0.25 else "wrong",
            "faithfulness": "supported" if score >= 0.75 else "partially_supported" if score >= 0.25 else "unsupported",
            "evidence_condition": "full" if score >= 0.75 else "partial",
            "technical_error": False,
        }
    h6 = analyze_h6(scores=scores, answer_outcomes=outcomes, question_meta=meta, resamples=100)
    assert h6["decision"]["status"] in ("supported_association_only", "inconclusive", "insufficient_data")
    assert "not" in h6["decision"].get("reason", "").lower() or h6["decision"]["status"] == "supported_association_only"
    # H7 weak vs strong heading structure
    meta7 = {}
    s7 = {"11": {}, "5": {}}
    for i in range(15):
        qid = f"qw{i:08d}"
        meta7[qid] = _meta(qid, f"DW{i % 3}", doc_features={
            "pdf_page_count": 300, "length_bucket": ">200",
            "heading_quality_class": "weak", "scan_like_ratio": 0.0,
        })
        s7["11"][qid] = 0.5
        s7["5"][qid] = 0.5
    for i in range(15):
        qid = f"qs{i:08d}"
        meta7[qid] = _meta(qid, f"DS{i % 3}", doc_features={
            "pdf_page_count": 300, "length_bucket": ">200",
            "heading_quality_class": "strong", "scan_like_ratio": 0.0,
        })
        s7["11"][qid] = 0.9
        s7["5"][qid] = 0.5
    h7 = analyze_h7(scores=s7, question_meta=meta7, resamples=100)
    assert h7["subsets"]["weak_n"] == 15 and h7["subsets"]["strong_n"] == 15
    assert h7["weak_absence_ok"] is True
    assert h7["status"] == "supported"


def test_global_holm_thresholds_and_document_features_file_exist():
    fake = {
        "H1": {"tests": {"primary_paraphrase": {"permutation_p": 0.01}}},
        "H2": {"tests": {"primary_proper_or_date_vs_hybrid": {"permutation_p": 0.04}}},
        "H3": {"tests": {"hybrid_vs_bm25": {"permutation_p": 0.02}, "hybrid_vs_dense": {"permutation_p": 0.03}}},
        "H4": {"tests": {"x": {"permutation_p": 0.2}}},
        "H5": {"accuracy_test": {"permutation_p": 0.5}},
        "H6": {},
        "H7": {"paired_effects": {"weak": {"permutation_p": 0.6}}},
    }
    holm = apply_global_holm(fake)
    assert holm["family_size"] == 6
    assert all(0 <= v <= 1 for v in holm["adjusted_p"].values())
    assert DECISION_THRESHOLDS["non_inferiority_margin"] == 0.05
    assert DECISION_THRESHOLDS["h1_primary_type"] == "paraphrase"
    features_path = Path(__file__).resolve().parents[2] / "data" / "v1" / "document_features.json"
    assert features_path.exists()
