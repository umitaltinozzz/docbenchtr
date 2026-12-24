"""K10, K8, Ö1-Ö10, K11, S2-S7: corpus pages, question schema, filters, sampling, annotation."""
from __future__ import annotations

from pathlib import Path

import pytest

from docbenchtr.v1.corpus import (
    build_common_page_representations,
    extract_pdf_pages,
    reconcile_page_count,
    split_pdf_text_output,
)
from docbenchtr.v1.corpus.model import validate_corpus, validate_document_record
from docbenchtr.v1.corpus.pages import (
    ExtractionConfig,
    PageIntegrityError,
    PageRecord,
    page_text_statistics,
    pdf_reader_page_count,
)
from docbenchtr.v1.questions import (
    AnnotationLockedError,
    adjudicate,
    allocate_sqrt_quotas,
    apply_edit,
    assign_primary_type,
    build_evidence_clusters,
    cohen_kappa,
    compare_blind,
    content_overlap,
    direct_location_reference,
    filter_question,
    lock_annotation,
    new_blind_record,
    new_question_record,
    normalize_turkish,
    redistribute_quota,
    select_human_audit,
    select_stability_subset,
    split_clusters_dev_test,
    validate_question,
    weighted_error_rate,
)


def test_k10_trailing_blank_pages_preserved_and_reconciled():
    # 4 physical pages: p1, p2, blank, blank.
    full_text = "birinci\f\nikinci\f\f\f"
    pages = split_pdf_text_output(full_text, physical_page_count=4)
    assert pages == ["birinci", "ikinci", "", ""]
    # Physical count authoritative: shorter extraction is padded, longer is an error.
    assert reconcile_page_count(["a"], 3) == ["a", "", ""]
    with pytest.raises(PageIntegrityError):
        reconcile_page_count(["a", "b", "c"], 2)


def test_k10_real_pdf_reader_and_blank_scan_pages(tmp_path: Path):
    PyPDF2 = pytest.importorskip("PyPDF2")
    writer = PyPDF2.PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=200, height=200)
    pdf_path = tmp_path / "blank_scan.pdf"
    with pdf_path.open("wb") as output:
        writer.write(output)
    assert pdf_reader_page_count(pdf_path) == 3
    records = extract_pdf_pages(pdf_path, "scan_doc", ExtractionConfig())
    assert len(records) == 3
    assert [r.page_number for r in records] == [1, 2, 3]
    assert all(r.ocr_required for r in records)
    assert all(r.text_source == "unavailable" for r in records)
    # Fixed OCR fills missing text layer; visual identity unchanged.
    ocr = {3: "OCR ile bulunan son sayfa metni " + "dolgu " * 20}
    records2 = extract_pdf_pages(
        pdf_path, "scan_doc", ExtractionConfig(),
        ocr_texts=ocr,
        page_images={1: (None, "img-sha-p1"), 2: (None, "img-sha-p2"), 3: (None, "img-sha-p3")},
    )
    assert records2[2].text_source == "ocr" and records2[2].ocr_applied
    assert records2[0].image_sha256 == "img-sha-p1"
    build_common_page_representations(records2, physical_page_count=3)
    with pytest.raises(PageIntegrityError):
        build_common_page_representations(records2[:2], physical_page_count=3)
    stats = page_text_statistics(records2)
    assert stats["page_count"] == 3 and stats["text_page_count"] == 1


def test_document_schema_and_duplicate_copy_rejection():
    record = {
        "document_id": "h01_doc", "code": "H01", "field": "hukuk", "title": "Kanun",
        "institution": "Kurum", "family": "mevzuat", "language": "tr",
        "source_url": "https://example.org/a.pdf", "final_url": "https://example.org/a.pdf",
        "sha256": "a" * 64, "pdf_page_count": 18, "likely_scanned": False,
        "scan_verified_by_image": False, "structure_flags": ["headings", "tables"],
    }
    assert validate_document_record(record) == []
    bad = {**record, "sha256": "xyz", "pdf_page_count": 0}
    assert any("sha256" in e for e in validate_document_record(bad))
    assert any("pdf_page_count" in e for e in validate_document_record(bad))
    duplicate = {**record, "document_id": "h02_doc"}
    assert any("duplicate PDF copy" in e for e in validate_corpus([record, duplicate]))
    scan_bad = {**record, "likely_scanned": True, "scan_verified_by_image": True, "pages_zero_text": 0}
    assert any("zero_text" in e for e in validate_document_record(scan_bad))


def _valid_question(**overrides):
    groups = [{"id": "A", "alternatives": [[1, 2]]}]
    base = new_question_record(
        document_id="doc1", original_question="Başvuru süresi nedir?",
        generator_model="A-model", generator_revision="rev1", prompt_hash="p", seed=1,
        answerable=True, question_type="direct_fact", difficulty=1,
        difficulty_reason="tek bilgi", origin="model_generated",
        evidence_groups=groups,
        required_claims=[{"group_id": "A", "text": "Süre 15 gündür."}],
        reference_answer="15 gün",
        evidence_spans=[
            {"group_id": "A", "alternative_index": 0, "page": 1, "quote": "15 gün"},
            {"group_id": "A", "alternative_index": 0, "page": 2, "quote": "geçer"},
        ],
        tags=["numeric_unit"],
    )
    base.update(overrides)
    return base


def test_s6_neutral_id_survives_type_change_and_s7_edit_history():
    record = _valid_question()
    assert validate_question(record) == []
    qid = record["question_id"]
    edited = apply_edit(
        record,
        changes={"question_type": "paraphrase", "question": "Sürem ne kadar?"},
        reason="düzeltme", actor="builder", timestamp="2026-12-17T10:00:00Z",
    )
    assert edited["question_id"] == qid
    assert edited["original_question"] == "Başvuru süresi nedir?"
    assert edited["question"] == "Sürem ne kadar?"
    assert len(edited["edit_history"]) == 1
    assert edited["needs_reverification"] is True
    assert edited["question_type"] == "paraphrase"


def test_s3_types_and_priority():
    assert assign_primary_type(unanswerable=True, required_visual=True, cross_section=True) == "unanswerable"
    assert assign_primary_type(required_visual=True, cross_section=True, distractor=True) == "table_visual"
    assert assign_primary_type(cross_section=True, distractor=True) == "cross_section"
    assert assign_primary_type(distractor=True, paraphrase=True) == "distractor"
    assert assign_primary_type(paraphrase=True) == "paraphrase"
    assert assign_primary_type() == "direct_fact"
    for qtype in ("direct_fact", "paraphrase", "cross_section", "distractor", "unanswerable", "table_visual"):
        record = _valid_question(question_type=qtype, answerable=True) if qtype != "unanswerable" else new_question_record(
            document_id="doc1", original_question="Yok mu?", generator_model="m", generator_revision="r",
            prompt_hash="p", seed=1, answerable=False, question_type="unanswerable", difficulty=2,
            difficulty_reason="yok", origin="model_generated", negative_evidence_pages=[1],
            unanswerable_reason="bilgi yok",
        )
        assert not any("unknown question_type" in e for e in validate_question(record))


def test_s4_direct_location_rejected_in_main_but_control_group_allowed():
    assert direct_location_reference("Madde 5'e göre süre nedir?") is not None
    assert direct_location_reference("sayfa 12'deki bilgi nedir?") is not None
    assert direct_location_reference("Tablo 3'teki değer nedir?") is not None
    assert direct_location_reference("Başvuru süresi kaç gündür?") is None
    flags = filter_question("MADDE 5 hükmüne göre süre nedir?", "Madde 5 süre 15 gündür", control_group=False)
    assert flags["direct_location_reject_main"] is True
    assert flags["accepted_main"] is False
    control = filter_question("MADDE 5 hükmüne göre süre nedir?", "Madde 5 süre 15 gündür", control_group=True)
    assert control["accepted_main"] is True


def test_o3_normalization_overlap_and_undefined():
    assert normalize_turkish("İSTANBUL’DA IŞIK") == "istanbul da ışık"
    overlap = content_overlap("Başvuru süresi kaç gündür?", "Başvurunun süresi 15 gündür.")
    assert overlap["content_word_count"] >= 2
    assert overlap["raw"] is not None and 0 <= overlap["raw"] <= 1
    assert overlap["stemmed"] is not None
    undefined = content_overlap("nedir ve için", "Başka bir metin")
    assert undefined["raw"] is None and undefined["stemmed"] is None
    flags = filter_question("Başvuru süresi kaç gündür?", "Başvuru süresi kaç gündür?", max_duplicate_cosine=0.95)
    assert flags["overlap_flag_raw"] is True
    assert flags["near_duplicate_flag"] is True
    assert "near_duplicate_flag" in flags["inspection_flags"]


def test_o5_sqrt_quota_allocation_and_redistribution():
    quotas = allocate_sqrt_quotas({"a": 100, "b": 100, "c": 400}, total=150)
    assert sum(quotas.values()) == 150
    assert quotas["c"] > quotas["a"]
    equal = allocate_sqrt_quotas({"b": 50, "a": 50}, total=7)
    assert equal == {"a": 4, "b": 3}
    redistributed = redistribute_quota({"a": 50, "b": 50, "c": 50}, {"a": 20}, {"b": 60, "c": 60})
    assert redistributed["a"] == 30
    assert redistributed["b"] <= 60 and redistributed["c"] <= 60
    assert sum(redistributed.values()) == 150


def test_o7_linked_clusters_split_whole_and_zero_overlap():
    records = []
    for i in range(100):
        answerable = i % 20 != 0
        record = {
            "question_id": f"q{i:08d}",
            "document_id": f"doc{i % 4}",
            "field": ["F1", "F2"][i % 2],
            "question_type": "unanswerable" if not answerable else "direct_fact",
            "answerable": answerable,
            "evidence_groups": (
                [{"id": "A", "alternatives": [[i // 10 + 1]]}] if answerable else []
            ),
            "evidence_spans": (
                [{"page": i // 10 + 1, "quote": f"ortak kanıt metni {i // 10}" * 4}]
                if answerable else []
            ),
        }
        records.append(record)
    clusters = build_evidence_clusters(records)
    # Indirect links through shared evidence pages create clusters.
    assert len(clusters["clusters"]) < len(records)
    split = split_clusters_dev_test(records, clusters)
    assert split["cluster_overlap"] == 0
    assert split["dev_count"] + split["test_count"] == len(records)
    for members in clusters["clusters"].values():
        assert len({split["split_of"][qid] for qid in members}) == 1
    dev = {q for q, s in split["split_of"].items() if s == "dev"}
    test = {q for q, s in split["split_of"].items() if s == "test"}
    assert not (dev & test)


def test_o9_human_audit_strata_disjoint_100_and_weighted_error():
    records = []
    for field in ("F1", "F2", "F3", "F4", "F5"):
        for i in range(40):
            qid = f"q{len(records):08d}"
            scenario = i % 10
            record = {
                "question_id": qid, "field": field, "answerable": True,
                "question_type": "direct_fact", "final_decision": "accept", "tags": [],
            }
            if scenario == 0:
                record.update(answerable=False, question_type="unanswerable", final_decision="accept")
            elif scenario == 1:
                record.update(question_type="table_visual")
            elif scenario == 2:
                record.update(annotation_disagreement=True)
            elif scenario == 3:
                record.update(final_decision="reject")
            records.append(record)
    audit = select_human_audit(records, seed=42)
    assert audit["total_selected"] == 100
    ids = audit["selected_ids"]
    assert len(ids) == len(set(ids)) == 100
    by_field = {}
    for item in audit["selected"]:
        by_field[item["field"]] = by_field.get(item["field"], 0) + 1
    assert all(count == 20 for count in by_field.values())
    # Strata ordering: a record in an earlier stratum cannot be counted in a later stratum.
    for field_info in audit["fields"]:
        strata = field_info["strata"]
        assert set(strata["unanswerable"]["sampled_ids"]).isdisjoint(strata["accepted_remaining"]["sampled_ids"])
        assert strata["unanswerable"]["sampled_count"] <= strata["unanswerable"]["population_size"]
    # Weighted error: one stratum all wrong contributes N/N_total.
    stats = [
        {"stratum": "A", "population_size": 80, "sampled_count": 10},
        {"stratum": "B", "population_size": 20, "sampled_count": 10},
    ]
    weighted = weighted_error_rate(stats, {"A": 0, "B": 5}, total_population=100)
    assert weighted["weighted_error_rate"] == pytest.approx((80 / 100) * 0 + (20 / 100) * 0.5)


def test_o16_stability_subset_100_balanced_unique():
    questions = []
    for field in ("F1", "F2", "F3", "F4", "F5"):
        for i in range(50):
            questions.append({
                "question_id": f"q{len(questions):08d}",
                "field": field,
                "question_type": ["direct_fact", "paraphrase", "cross_section"][i % 3],
                "question": "kelime " * (6 + (i % 20)),
                "answerable": True,
            })
    subset = select_stability_subset(questions, per_field=20, seed=7)
    assert subset["total_selected"] == 100
    assert len(set(subset["selected_ids"])) == 100
    ids = set(subset["selected_ids"])
    for field in ("F1", "F2", "F3", "F4", "F5"):
        assert sum(1 for q in subset["selected"] if q["field"] == field) == 20


def test_o10_kappa_and_agreement_metrics():
    perfect = cohen_kappa(["accept", "reject", "edit"], ["accept", "reject", "edit"])
    assert perfect["kappa"] == pytest.approx(1.0)
    constant = cohen_kappa(["accept", "accept"], ["accept", "accept"])
    assert constant["kappa"] is None and constant["reason"]
    from docbenchtr.v1.questions.agreement import agreement_report
    record = {
        "evidence_groups": [{"id": "A", "alternatives": [[1], [2]]}],
    }
    annotations = {
        "B": {"locked": True, "decision": "accept", "question_type": "direct_fact", "answerable": True,
              "evidence_groups": [{"id": "local1", "alternatives": [[1], [2]]}], "required_claims": []},
        "C": {"locked": True, "decision": "edit", "question_type": "direct_fact", "answerable": True,
              "evidence_groups": [{"id": "other", "alternatives": [[2], [1]]}], "required_claims": []},
    }
    report = agreement_report([{**record, "annotations": annotations}])
    assert report["paired_records"] == 1
    # Both map to accept_or_edit -> constant class; kappa is explicitly undefined.
    assert report["decision_binary"]["kappa"] is None
    assert report["decision_binary"]["reason"]
    assert report["page_exact_match"]["rate"] == pytest.approx(1.0)
    assert report["page_jaccard"]["mean"] == pytest.approx(1.0)
    assert report["evidence_structure_exact"]["rate"] == pytest.approx(1.0)


def test_k11_blind_lock_and_adjudication_order():
    b = new_blind_record(
        annotator="B", question_id="q00000001", decision="accept", question_type="direct_fact",
        answerable=True, difficulty=1, evidence_groups=[{"id": "A", "alternatives": [[1]]}],
        required_claims=[{"group_id": "A", "text": "x"}], reference_answer="x",
    )
    c = new_blind_record(
        annotator="C", question_id="q00000001", decision="reject", question_type="direct_fact",
        answerable=True, difficulty=1, evidence_groups=[{"id": "A", "alternatives": [[2]]}],
        required_claims=[{"group_id": "A", "text": "x"}], reference_answer="x",
        reject_code="R1-yanlis-kaynak", rationale="sayfa yanlış",
    )
    with pytest.raises(AnnotationLockedError):
        compare_blind(b, c)
    locked_b = lock_annotation(b, timestamp="t1")
    locked_c = lock_annotation(c, timestamp="t2")
    with pytest.raises(AnnotationLockedError):
        lock_annotation(locked_b)
    comparison = compare_blind(locked_b, locked_c, builder_proposal={"answerable": True, "evidence_groups": [{"id": "A", "alternatives": [[1]]}]})
    assert comparison["agreement"] is False
    assert "decision" in comparison["disagreements"]
    verdict = adjudicate(
        locked_b, locked_c, adjudicator_model="judge-family", decision="accept",
        rationale="gerekçe", presentation_order=["C", "B"],
    )
    assert verdict["first_round_preserved"] is True
    assert verdict["presentation_order"] == ["C", "B"]
    assert locked_b["decision"] == "accept" and locked_c["decision"] == "reject"
