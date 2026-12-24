"""Ö9 / KILAVUZ §6.2: blind human-review packet, decisions, weighted summary and screen."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from docbenchtr.v1.questions.sampling import weighted_error_rate
from docbenchtr.v1.report import human_review
from docbenchtr.v1.report.human_review import (
    PUBLIC_ITEM_KEYS,
    apply_human_review_decision,
    build_blind_review_packet,
    weighted_error_summary,
)


def _question_record(**overrides):
    record = {
        "question_id": "q1a2b3c4",
        "document_id": "doc_hukuk_1",
        "field": "hukuk",
        "question": "Başvuru süresi kaç gündür?",
        "original_question": "Başvuru süresi kaç gündür?",
        "answerable": True,
        "question_type": "direct_fact",
        "difficulty": 1,
        "difficulty_reason": "tek hüküm",
        "evidence_groups": [{"id": "A", "alternatives": [[3], [12]]}],
        "required_claims": [{"group_id": "A", "text": "on beş gün"}],
        "reference_answer": "On beş gündür.",
        "evidence_spans": [{"group_id": "A", "alternative_index": 0, "page": 3, "quote": "on beş gün"}],
        "annotations": {"B": {"locked": True, "decision": "accept"}, "C": {"locked": True, "decision": "reject"}},
        "adjudication": {"decision": "accept", "adjudicator_model": "m", "rationale": "r"},
        "human_audit": None,
        "final_decision": "accept",
        "decision": "accept",
        "tags": ["requires_visual"],
        "negative_evidence_pages": [9],
        "unanswerable_reason": None,
        "origin": "model_generated",
        "generator_model": "builder-A",
        "generator_revision": "r1",
        "prompt_hash": "abc",
    }
    record.update(overrides)
    return record


def test_packet_public_item_is_blind_and_separates_post_decision():
    record = _question_record()
    sample_item = {
        "question_id": "q1a2b3c4",
        "field": "hukuk",
        "stratum": "disagreement",
        "seed": 123,
        "inclusion_probability": 0.5,
        "weight": 2.0,
        "record": record,
    }
    packet = build_blind_review_packet(
        [sample_item],
        page_texts_by_doc={
            "doc_hukuk_1": {1: "kapak", 2: "içindekiler", 3: "Başvuru süresi on beş gündür."}
        },
        page_images_by_doc={"doc_hukuk_1": {3: "data/v1/pages/doc_hukuk_1/p3.png"}},
    )
    assert packet["schema_version"] == human_review.HUMAN_REVIEW_PACKET_VERSION
    assert packet["blind"] is True
    assert packet["post_decision_hidden_until_lock"] is True
    assert packet["total_items"] == 1 and len(packet["items"]) == 1
    item = packet["items"][0]
    public = item["public"]

    forbidden = {
        "evidence_groups",
        "reference_answer",
        "question_type",
        "annotations",
        "stratum",
        "decision",
        "adjudication",
        "answerable",
        "final_decision",
        "agent_proposal",
    }
    assert forbidden.isdisjoint(public)
    assert set(public) <= PUBLIC_ITEM_KEYS
    # No hidden values leak through the serialized public section either.
    serialized_public = json.dumps(public, ensure_ascii=False)
    for secret in ("On beş gündür.", "direct_fact", "disagreement", "required_claims", "adjudication", "builder-A"):
        assert secret not in serialized_public

    assert public["question_id"] == "q1a2b3c4"
    assert public["question"] == "Başvuru süresi kaç gündür?"
    assert public["document_id"] == "doc_hukuk_1"
    assert [page["page"] for page in public["pages"]] == [1, 2, 3]
    assert public["pages"][2]["text"] == "Başvuru süresi on beş gündür."
    assert public["page_images"] == [{"page": 3, "path": "data/v1/pages/doc_hukuk_1/p3.png"}]
    assert public["page_count"] == 3

    # Real human_audit stays null until a human submits; hidden data lives post_decision.
    assert item["human_audit"] is None
    post = item["post_decision"]
    assert post["hidden_until_decision_lock"] is True
    assert post["stratum"] == "disagreement"
    assert post["agent_proposal"]["decision"] == "accept"
    assert post["agent_proposal"]["question_type"] == "direct_fact"
    assert post["agent_proposal"]["reference_answer"] == "On beş gündür."
    assert post["agent_proposal"]["evidence_pages"] == [3, 12]
    assert post["adjudication"]["decision"] == "accept"
    assert post["annotations"]["B"]["locked"] is True
    assert post["selection"]["seed"] == 123
    json.dumps(packet, ensure_ascii=False)


def test_packet_accepts_merged_items_and_raw_records_selection():
    # Merged sample item (question record fields plus stratum/field).
    merged = _question_record()
    merged.update({"stratum": "unanswerable", "field": "hukuk"})
    packet = build_blind_review_packet([merged], page_texts_by_doc=None, page_images_by_doc=None)
    assert packet["items"][0]["public"]["pages"] == []
    assert packet["items"][0]["public"]["page_images"] == []
    assert packet["items"][0]["post_decision"]["stratum"] == "unanswerable"

    # Raw question records without stratum are selected with select_human_audit.
    raw_records = []
    for index in range(20):
        raw_records.append({
            "question_id": f"q{index:08x}",
            "document_id": "doc_hukuk_1",
            "field": "hukuk",
            "question": f"Soru {index}?",
            "answerable": True,
            "question_type": "direct_fact",
            "final_decision": "accept",
            "tags": [],
            "evidence_groups": [{"id": "A", "alternatives": [[index + 1]]}],
            "reference_answer": f"Cevap {index}",
            "annotations": {},
            "adjudication": None,
        })
    raw_packet = build_blind_review_packet(raw_records)
    assert 0 < raw_packet["total_items"] <= 20
    for item in raw_packet["items"]:
        assert set(item["public"]) <= PUBLIC_ITEM_KEYS
        assert "reference_answer" not in item["public"]
        assert item["human_audit"] is None
        assert item["post_decision"]["stratum"] in {
            "unanswerable", "visual_or_scanned", "disagreement", "rejected_remaining", "accepted_remaining"
        }


def test_assert_blind_guard_rejects_leaked_keys():
    with pytest.raises(AssertionError):
        human_review._assert_blind_public_item({
            "item_id": "q1", "question_id": "q1", "field": "hukuk", "question": "?",
            "document_id": "d", "pages": [], "page_images": [], "page_count": 0,
            "reference_answer": "leaked",
        })


def test_apply_decision_requires_explicit_decided_by_and_validates():
    base_args = ("q1a2b3c4", "accept", True, [12, 3, 3], "sufficient", "not", "2026-12-17T10:00:00+00:00")
    with pytest.raises(ValueError):
        apply_human_review_decision(*base_args)  # decided_by omitted, never auto-filled
    with pytest.raises(ValueError):
        apply_human_review_decision(*base_args, decided_by=None)
    with pytest.raises(ValueError):
        apply_human_review_decision(*base_args, decided_by="")
    with pytest.raises(ValueError):
        apply_human_review_decision(*base_args, decided_by="agent:builder")

    record = apply_human_review_decision(*base_args, decided_by="human:Umit")
    with pytest.raises(ValueError):
        apply_human_review_decision(*base_args, decided_by="human:Umit", page_count=11)
    for answerable, pages in [(True, []), (False, [1])]:
        with pytest.raises(ValueError):
            apply_human_review_decision("q1", "accept", answerable, pages, "sufficient", decided_by="human:Umit")
    assert record["packet_item_id"] == "q1a2b3c4"
    assert record["decision"] == "accept"
    assert record["answerable"] is True
    assert record["evidence_pages"] == [3, 12]
    assert record["evidence_sufficiency"] == "sufficient"
    assert record["note"] == "not"
    assert record["decided_by"] == "human:Umit"
    assert record["timestamp"] == "2026-12-17T10:00:00+00:00"
    assert record["decided_at"] == record["timestamp"]
    assert record["agent_labels_mutated"] is False

    # Auto timestamp when not supplied.
    auto = apply_human_review_decision(
        "q1", "reject", False, [], "not_applicable", "", None, decided_by="human:Umit"
    )
    assert auto["timestamp"] == auto["decided_at"] and auto["timestamp"]

    # Validation of decision, answerable, evidence pages, sufficiency.
    with pytest.raises(ValueError):
        apply_human_review_decision("q1", "maybe", True, [1], "sufficient", "", None, decided_by="human:Umit")
    with pytest.raises(ValueError):
        apply_human_review_decision("q1", "accept", None, [1], "sufficient", "", None, decided_by="human:Umit")
    with pytest.raises(ValueError):
        apply_human_review_decision("q1", "accept", True, [0], "sufficient", "", None, decided_by="human:Umit")
    with pytest.raises(ValueError):
        apply_human_review_decision("q1", "accept", True, [True], "sufficient", "", None, decided_by="human:Umit")
    with pytest.raises(ValueError):
        apply_human_review_decision("q1", "accept", True, [1], "bogus", "", None, decided_by="human:Umit")
    with pytest.raises(ValueError):
        apply_human_review_decision("q1", "accept", True, [1], None, "", None, decided_by="human:Umit")


def test_weighted_error_summary_reuses_weighted_error_rate_and_flattens_fields():
    stats = [
        {"stratum": "accepted_remaining", "population_size": 80, "sampled_count": 2},
        {"stratum": "rejected_remaining", "population_size": 20, "sampled_count": 1},
    ]
    decisions = [
        {"item_id": "q1", "stratum": "accepted_remaining", "decision": "accept"},
        {"item_id": "q2", "stratum": "accepted_remaining", "decision": "edit"},
        {"item_id": "q3", "stratum": "rejected_remaining", "decision": "reject"},
    ]
    summary = weighted_error_summary(decisions, stats)
    expected = weighted_error_rate(stats, {"accepted_remaining": 0, "rejected_remaining": 1})
    assert summary["weighted_error_rate"] == pytest.approx(expected["weighted_error_rate"])
    assert summary["weighted_error_rate"] == pytest.approx(0.2)
    assert summary["errors_by_stratum"] == {"accepted_remaining": 0, "rejected_remaining": 1}
    assert summary["decided_count"] == 3 and summary["total_sampled"] == 3
    assert summary["unmatched_strata"] == []

    # Agent-vs-human binary discrepancy counts as an error when agent_decision is attached.
    agent_disagree = [
        {"item_id": "q4", "stratum": "accepted_remaining", "decision": "reject", "agent_decision": "accept"},
        {"item_id": "q5", "stratum": "rejected_remaining", "decision": "edit", "agent_decision": "accept"},
    ]
    summary2 = weighted_error_summary(agent_disagree, stats)
    assert summary2["errors_by_stratum"] == {"accepted_remaining": 1, "rejected_remaining": 0}
    assert summary2["weighted_error_rate"] == pytest.approx((80 / 100) * (1 / 2))

    # select_human_audit-style nested fields are aggregated per stratum; _meta ignored.
    nested = {
        "fields": [
            {"field": "hukuk", "strata": {
                "accepted_remaining": {"population_size": 40, "sampled_count": 2},
                "rejected_remaining": {"population_size": 10, "sampled_count": 1},
                "_meta": {"remaining_shortfall": 0},
            }},
            {"field": "saglik", "strata": {
                "accepted_remaining": {"population_size": 40, "sampled_count": 2},
                "rejected_remaining": {"population_size": 10, "sampled_count": 1},
            }},
        ]
    }
    nested_summary = weighted_error_summary(decisions, nested)
    assert nested_summary["weighted_error_rate"] == pytest.approx(0.1)  # (20/100) * (1 / 2 nested samples)
    assert nested_summary["total_population"] == 100
    assert "_meta" not in nested_summary["contributions"]

    with pytest.raises(ValueError):
        weighted_error_summary([{"item_id": "q1", "decision": "accept"}], stats)


def test_human_review_html_exists_and_has_required_screen_contract():
    root = Path(__file__).resolve().parents[2]
    path = root / "report" / "human_review" / "index.html"
    assert path.is_file(), f"Missing human review screen: {path}"
    html = path.read_text(encoding="utf-8")
    assert len(html) > 2000

    # Bilingual decision buttons and keyboard shortcuts.
    for label in ("Accept", "Reject", "Edit", "Kabul", "Ret", "Düzelt"):
        assert label in html
    for key_check in ('key === "a"', 'key === "r"', 'key === "e"', '"keydown"'):
        assert key_check in html

    # Packet input/embedding, post-decision lock hiding, localStorage and export.
    for token in (
        "window.REVIEW_PACKET",
        'type="file"',
        "localStorage",
        "postDecisionPanel",
        "post_decision",
        "discrepancy",
        "human_audit",
        "decided_by",
        "human:Umit",
        "evidence_pages",
        "evidence_sufficiency",
        "answerable",
        "escapeHtml",
        "textContent",
        "exportDecisions",
        "human_review_decisions.json",
        "REVIEWER_ID",
        "awaiting",
    ):
        assert token in html, f"Missing expected screen token: {token}"

    # Self-contained: no external CDN/script/style references.
    assert "<script src=" not in html
    assert "cdn." not in html.lower()
    assert "https://" not in html and "http://" not in html
