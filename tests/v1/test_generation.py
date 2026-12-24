"""Generation output -> validated draft records (no provider calls)."""
from __future__ import annotations

import json

from docbenchtr.v1.questions.generation import drafts_from_model_output, prompt_hash


def _model_text(question="Başvuru süresi kaç gündür?", extra=None):
    draft = {
        "original_question": question,
        "answerable": True,
        "question_type": "direct_fact",
        "difficulty": 1,
        "difficulty_reason": "tek bilgi",
        "evidence_groups": [{"id": "A", "alternatives": [[1]]}],
        "required_claims": [{"group_id": "A", "text": "Süre 15 gündür."}],
        "reference_answer": "15 gün",
        "evidence_spans": [{"group_id": "A", "alternative_index": 0, "page": 1, "quote": "Başvuru süresi 15 gündür."}],
        "negative_evidence_pages": [],
        "unanswerable_reason": None,
        "tags": [],
        "origin": "model_generated",
    }
    if extra:
        draft.update(extra)
    return json.dumps({"drafts": [draft]}, ensure_ascii=False)


def test_generation_draft_validation_and_pending_status():
    result = drafts_from_model_output(
        model_text=_model_text(),
        document_id="doc1",
        page_texts={1: "Başvuru süresi 15 gündür. Başka metin."},
        generator_model="claude",
        generator_revision="sonnet-probe",
        prompt_hash_value=prompt_hash("p"),
    )
    assert result["parse_ok"] is True
    assert result["pending_count"] == 1
    draft = result["drafts"][0]
    assert draft["schema_valid"] is True
    assert draft["status"] == "pending_blind_annotation"
    assert draft["record"]["human_audit"] is None
    assert draft["record"]["question_id"].startswith("q")


def test_generation_direct_location_and_bad_schema_rejected():
    bad_location = drafts_from_model_output(
        model_text=_model_text("Madde 1'e göre süre kaç gündür?"),
        document_id="doc1",
        page_texts={1: "Başvuru süresi 15 gündür."},
        generator_model="claude", generator_revision="r", prompt_hash_value="h",
    )
    assert bad_location["drafts"][0]["status"] == "rejected_filter"
    malformed = json.dumps({"drafts": [{"original_question": "Soru?", "answerable": True,
                                         "evidence_groups": [], "question_type": "direct_fact"}]})
    bad_schema = drafts_from_model_output(
        model_text=malformed, document_id="doc1", page_texts={1: "metin"},
        generator_model="claude", generator_revision="r", prompt_hash_value="h",
    )
    assert bad_schema["drafts"][0]["schema_valid"] is False
    assert bad_schema["drafts"][0]["status"] == "rejected_schema"
    not_json = drafts_from_model_output(
        model_text="cevap JSON değil", document_id="doc1", page_texts={},
        generator_model="claude", generator_revision="r", prompt_hash_value="h",
    )
    assert not_json["parse_ok"] is False
    fenced = drafts_from_model_output(
        model_text="```json\n" + _model_text() + "\n```", document_id="doc1",
        page_texts={1: "Başvuru süresi 15 gündür."},
        generator_model="claude", generator_revision="r", prompt_hash_value="h",
    )
    assert fenced["parse_ok"] is True
    assert fenced["extraction_mode"] == "fenced_json"
    assert fenced["pending_count"] == 1
    with_extra_tag = drafts_from_model_output(
        model_text=_model_text(extra={"tags": ["tarih", "numeric_unit"]}),
        document_id="doc1", page_texts={1: "Başvuru süresi 15 gündür."},
        generator_model="claude", generator_revision="r", prompt_hash_value="h",
    )
    record = with_extra_tag["drafts"][0]["record"]
    assert with_extra_tag["pending_count"] == 1
    assert record["tags"] == ["numeric_unit"]
    assert record["model_suggested_tags"] == ["tarih"]
