"""K1, Ö11, Ö12, K8, K9: grouped evidence metrics and question scoring."""
from __future__ import annotations

import math

import pytest

from docbenchtr.v1.evaluate import (
    aggregate_scores,
    evaluate_question_row,
    ndcg_group_at_k,
    score_evidence,
    standard_binary_ndcg,
)
from docbenchtr.v1.questions.schema import new_question_record, validate_question

GROUPS = [
    {"id": "A", "alternatives": [[10], [80]]},
    {"id": "B", "alternatives": [[20, 21], [90]]},
]


@pytest.mark.parametrize(
    "ranking,recall,complete",
    [
        ([10, 80], 0.5, 0.0),
        ([10, 20], 0.5, 0.0),
        ([80, 20, 21], 1.0, 1.0),
        ([80, 90], 1.0, 1.0),
        ([20], 0.0, 0.0),
    ],
)
def test_k1_required_examples(ranking, recall, complete):
    scores = score_evidence(ranking, GROUPS)
    assert scores["recall@5"] == pytest.approx(recall)
    assert scores["complete@5"] == pytest.approx(complete)
    assert scores["recall@1"] == pytest.approx(recall if 1 in ranking else 0.0) or scores["recall@5"] == recall


def test_k1_same_page_can_complete_two_groups():
    groups = [{"id": "A", "alternatives": [[10]]}, {"id": "B", "alternatives": [[10]]}]
    scores = score_evidence([10], groups)
    assert scores["recall@1"] == 1.0
    assert scores["complete@5"] == 1.0
    value, details = ndcg_group_at_k([10], groups, k=10)
    assert value == pytest.approx(1.0)
    assert details["dcg"] == pytest.approx(2.0 / math.log2(2))


def test_multi_page_alternative_requires_all_pages():
    groups = [{"id": "B", "alternatives": [[20, 21], [90]]}]
    assert score_evidence([20, 21], groups)["complete@5"] == 1.0
    assert score_evidence([20], groups)["recall@5"] == 0.0
    assert score_evidence([21, 20], groups)["complete@5"] == 1.0
    # Parts of different alternatives cannot be combined: 20 + 90 is alt1 partial + alt2.
    assert score_evidence([20, 90], groups)["complete@5"] == 1.0  # 90 alone is valid


def test_rr_at_10_boundaries_and_complete_cutoffs():
    groups = [{"id": "A", "alternatives": [[1]]}]
    ranking = list(range(2, 12)) + [1]  # rank 11
    scores = score_evidence(ranking, groups)
    assert scores["rr@10"] == 0.0
    ranking_rank10 = list(range(2, 11)) + [1]
    assert score_evidence(ranking_rank10, groups)["rr@10"] == pytest.approx(0.1)
    # A 2-page alternative completed at rank 10 earns RR 0.1
    groups2 = [{"id": "A", "alternatives": [[9, 10]]}]
    assert score_evidence(list(range(1, 11)), groups2)["rr@10"] == pytest.approx(0.1)
    assert score_evidence(list(range(1, 10)), groups2)["rr@10"] == 0.0


def test_complete_at_5_vs_10():
    groups = [{"id": "A", "alternatives": [[8]]}]
    scores = score_evidence([1, 2, 3, 4, 5, 6, 7, 8], groups)
    assert scores["complete@5"] == 0.0
    assert scores["complete@10"] == 1.0
    assert scores["recall@5"] == 0.0
    assert scores["recall@10"] == 1.0


def test_many_disjoint_alternatives_have_exact_group_ideal():
    groups = [
        {"id": "A", "alternatives": [[i] for i in range(1, 7)]},
        {"id": "B", "alternatives": [[i] for i in range(7, 36)]},
    ]
    assert ndcg_group_at_k([6, 35], groups, k=10)[0] == pytest.approx(1)
    assert ndcg_group_at_k([6, 1, 7], groups, k=10)[0] == pytest.approx(
        standard_binary_ndcg([6, 1, 7], [6, 7], k=10)
    )
    assert ndcg_group_at_k([6], groups, k=1)[0] == pytest.approx(1)


def test_group_ndcg_matches_standard_binary_ndcg_for_distinct_single_pages():
    groups = [{"id": "A", "alternatives": [[2]]}, {"id": "B", "alternatives": [[4]]}]
    for ranking in ([2, 4], [4, 2], [1, 4, 3, 2], [9, 8, 2]):
        value, _ = ndcg_group_at_k(ranking, groups, k=10)
        assert value == pytest.approx(standard_binary_ndcg(ranking, [2, 4], k=10))


def test_zero_idcg_marked_undefined():
    value, details = ndcg_group_at_k([1, 2], GROUPS, k=0)
    assert value is None
    assert details["undefined_reason"] == "zero_idcg"


def test_ndcg_gain_credited_once_across_pages():
    groups = [{"id": "A", "alternatives": [[1], [2]]}, {"id": "B", "alternatives": [[3]]}]
    value, details = ndcg_group_at_k([1, 2, 3], groups, k=10)
    # At rank 1 group A completed (gain 1); rank 2 duplicate alternative earns 0.
    expected_dcg = 1.0 / math.log2(2) + 0.0 + 1.0 / math.log2(4)
    assert details["dcg"] == pytest.approx(expected_dcg)
    assert value is not None and value <= 1.0


def test_invalid_evidence_groups_fail_loudly():
    with pytest.raises(ValueError):
        score_evidence([1], [])
    with pytest.raises(ValueError):
        score_evidence([1], [{"id": "A", "alternatives": [[]]}])
    with pytest.raises(ValueError):
        score_evidence([1], [{"id": "A", "alternatives": [[1]]}, {"id": "A", "alternatives": [[2]]}])
    with pytest.raises(ValueError):
        score_evidence([0], [{"id": "A", "alternatives": [[1]]}])


def _question(answerable=True, groups=None, qid="q00000001", qtype="direct_fact"):
    groups = groups or GROUPS
    if answerable:
        claims = [{"group_id": g["id"], "text": f"claim {g['id']}"} for g in groups]
        spans = []
        for group in groups:
            for alt_index, alternative in enumerate(group["alternatives"]):
                for page in alternative:
                    spans.append({
                        "group_id": group["id"],
                        "alternative_index": alt_index,
                        "page": page,
                        "quote": f"page {page} quote",
                    })
        return new_question_record(
            document_id="doc1",
            original_question="Soru metni nedir?",
            generator_model="gen",
            generator_revision="rev1",
            prompt_hash="abc",
            seed=1,
            answerable=True,
            question_type=qtype,
            difficulty=2,
            difficulty_reason="çok adımlı",
            origin="model_generated",
            evidence_groups=groups,
            required_claims=claims,
            reference_answer="Cevap",
            evidence_spans=spans,
        )
    return new_question_record(
        document_id="doc1",
        original_question="Belgede olmayan bilgi nedir?",
        generator_model="gen",
        generator_revision="rev1",
        prompt_hash="abc",
        seed=1,
        answerable=False,
        question_type="unanswerable",
        difficulty=2,
        difficulty_reason="belgede yok",
        origin="model_generated",
        negative_evidence_pages=[1, 2],
        unanswerable_reason="Gerekli bilgi sürümde bulunmuyor.",
    )


def test_k9_missing_span_for_second_alternative_is_rejected():
    question = _question()
    # Remove the span covering group A alternative [10] page 10 (keep other pages).
    question["evidence_spans"] = [
        span for span in question["evidence_spans"]
        if not (span["group_id"] == "A" and span["page"] == 10)
    ]
    errors = validate_question(question)
    assert any("evidence_spans must cover" in error for error in errors)


def test_k9_first_bent_only_cannot_claim_second_group():
    question = _question()
    question["required_claims"] = [{"group_id": "A", "text": "only A"}]
    errors = validate_question(question)
    assert any("every evidence group must have at least one required claim" in e for e in errors)


def test_k8_unanswerable_schema_and_retrieval_exclusion():
    question = _question(answerable=False)
    assert validate_question(question) == []
    row = evaluate_question_row([1, 2], question, status="completed")
    assert row["excluded_from_retrieval"] is True
    assert all(v is None for v in row["metrics"].values())
    bad = dict(question)
    bad["reference_answer"] = "uydurma"
    assert any("reference_answer null" in e for e in validate_question(bad))


def test_failed_is_zero_not_run_excluded_budget_partial_scored():
    question = _question()
    failed = evaluate_question_row([10, 80], question, status="failed")
    assert failed["metrics"]["recall@5"] == 0.0
    assert failed["metrics"]["complete@5"] == 0.0
    excluded = evaluate_question_row([10, 80], question, status="not_run")
    assert excluded["excluded_from_retrieval"] is True
    assert excluded["metrics"]["recall@5"] is None
    partial = evaluate_question_row(
        [10], question, status="budget_exhausted", budget_exhausted=True
    )
    assert partial["budget_exhausted"] is True
    assert partial["metrics"]["recall@5"] == pytest.approx(0.5)


def test_k12_three_averaging_levels_differ_correctly():
    questions = {}
    rows = []
    # Field F1: doc D1 has two questions (1.0, 0.0 -> mean .5); doc D2 one question (1.0)
    # Field F2: doc D3 one question (0.0)
    specs = [
        ("q1", "D1", "F1", "a", [1.0]),
        ("q2", "D1", "F1", "b", [0.0]),
        ("q3", "D2", "F1", "c", [1.0]),
        ("q4", "D3", "F2", "d", [0.0]),
    ]
    for qid, doc, field, cluster, values in specs:
        questions[qid] = {"field": field, "document_id": doc, "evidence_cluster_id": cluster}
        rows.append({
            "question_id": qid,
            "document_id": doc,
            "excluded_from_retrieval": False,
            "metrics": {"recall@5": values[0]},
        })
    # Add excluded rows that must not enter any mean.
    rows.append({
        "question_id": "q5", "document_id": "D2", "excluded_from_retrieval": True,
        "metrics": {"recall@5": None},
    })
    agg = aggregate_scores(
        rows,
        question_meta=questions,
        document_field={"D1": "F1", "D2": "F1", "D3": "F2"},
        metric="recall@5",
    )
    assert agg["question_mean"] == pytest.approx((1 + 0 + 1 + 0) / 4)
    assert agg["document_equal_mean"] == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert agg["field_equal_mean"] == pytest.approx(((0.5 + 1.0) / 2 + 0.0) / 2)
    assert agg["field_question_means"]["F1"] == pytest.approx(2 / 3)
    assert agg["counts"]["questions"] == 4
    assert agg["field_order"] == ["F1", "F2"]
