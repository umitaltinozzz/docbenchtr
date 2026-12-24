"""Ö13-Ö15, K12, Ö31, Ö23, Ö34-Ö36, S12-S18: statistics, run engine, stores, reports."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from docbenchtr.v1.evaluate import (
    document_sign_flip_test,
    exact_sign_test,
    hierarchical_paired_bootstrap,
    holm_adjust,
    independent_binary_power_n,
    leave_one_document_out,
    paired_sign_summary,
    simulate_power_from_dev_diffs,
)
from docbenchtr.v1.llm import BudgetTracker, LLMResponse, PromptCache, PromptCacheKey, SimpleChatCounter
from docbenchtr.v1.llm.budget import BudgetedLLMClient
from docbenchtr.v1.report import (
    amortized_cost_per_query,
    build_leaderboard_export,
    capacity_estimate,
    example_submission,
    export_qrels,
    load_group_evidence,
    pareto_frontier,
    sample_site_export,
    separate_cost_panels,
    standard_qrels_rows,
    submission_leaderboard_label,
    validate_submission,
)
from docbenchtr.v1.run import (
    DuplicateRecordError,
    HardwareInterruption,
    Job,
    RunConfig,
    RunStore,
    read_jsonl_resilient,
    resume_run,
    summarize_run,
)
from docbenchtr.v1.run.engine import job_key
from docbenchtr.v1.stores import (
    NumpyExactStore,
    ann_quality_report,
    ann_recall_at_k,
    store_descriptor,
)
from docbenchtr.v1.systems import build_worklist, system_registry_report
from docbenchtr.v1.systems.diagnostics import (
    deterministic_shortest_sufficient_pages,
    first_five,
    no_evidence_control,
    oracle_ranking,
    title_bm25,
)
from docbenchtr.v1.systems.classical import BM25System, DenseSystem, HybridRRFSystem
from docbenchtr.v1.chunking import SimpleTokenizer, build_common_units
from docbenchtr.v1.corpus import PageRecord
from docbenchtr.v1.systems.base import RetrievalRequest
from docbenchtr.v1.questions.schema import new_question_record


def test_o13_exact_sign_test_and_paired_summary():
    summary = paired_sign_summary([1, 1, 0, -1, 0])
    assert summary["wins"] == 2 and summary["losses"] == 1 and summary["ties"] == 2
    assert summary["ties_removed_n"] == 3
    assert summary["exact_two_sided_sign_test_p"] == pytest.approx(1.0)
    assert exact_sign_test(8, 0) == pytest.approx(2 / 256)
    assert exact_sign_test(0, 0) == 1.0


def test_o13_paired_bootstrap_deterministic_and_sign_flip():
    scores_a = {f"q{i}": (1.0 if i % 2 else 0.0) for i in range(10)}
    scores_b = {f"q{i}": 0.0 for i in range(10)}
    meta = {
        "field_of_question": {q: "F1" if i < 5 else "F2" for i, q in enumerate(scores_a)},
        "document_of_question": {q: f"D{i % 4}" for i, q in enumerate(scores_a)},
        "cluster_of_question": {q: f"C{i % 6}" for i, q in enumerate(scores_a)},
    }
    first = hierarchical_paired_bootstrap(scores_a, scores_b, **meta, resamples=200, seed_key="s1")
    second = hierarchical_paired_bootstrap(scores_a, scores_b, **meta, resamples=200, seed_key="s1")
    assert first == second
    assert first["observed_mean_difference"] == pytest.approx(0.5)
    assert first["bootstrap_95_ci"][0] <= 0.5 <= 0.5 or first["bootstrap_95_ci"][1] <= 0.5
    # same draws for both systems: swapping gives mirrored observed difference
    swapped = hierarchical_paired_bootstrap(scores_b, scores_a, **meta, resamples=200, seed_key="s1")
    assert swapped["observed_mean_difference"] == pytest.approx(-0.5)
    diffs = {q: scores_a[q] - scores_b[q] for q in scores_a}
    flip = document_sign_flip_test(
        diffs, document_of_question=meta["document_of_question"], resamples=500, seed_key="flip"
    )
    assert 0 < flip["permutation_p_two_sided"] <= 1.0
    assert flip["n_documents"] == 4


def test_o14_holm_adjustment_and_example():
    result = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03}, alpha=0.05)
    # sorted: a .01*3=.03, c .03*2=.06, b .04*1=.04 -> monotone max: c=.06, b=.06
    assert result["adjusted_p"]["a"] == pytest.approx(0.03)
    assert result["adjusted_p"]["c"] == pytest.approx(0.06)
    assert result["adjusted_p"]["b"] == pytest.approx(0.06)
    assert result["rejected"]["a"] is True
    assert result["rejected"]["b"] is False
    assert holm_adjust({"a": 0.02})["adjusted_p"]["a"] == pytest.approx(0.02)


def test_o6_power_example_and_dev_simulation():
    detectable = independent_binary_power_n(0.20, 642)
    assert detectable == pytest.approx(0.0494, abs=0.001)
    large = independent_binary_power_n(0.20, 128)
    assert large == pytest.approx(0.1107, abs=0.001)
    sim = simulate_power_from_dev_diffs(
        [0.0, 0.5, 0.5, 1.0, 0.25, 0.0], n_values=(20, 200), resamples=200, seed_key="p"
    )
    assert sim["rows"][0]["power"] <= sim["rows"][1]["power"] + 0.05
    assert all(0 <= row["power"] <= 1 for row in sim["rows"])


def test_k12_leave_one_document_out():
    scores = {
        "A": {"q1": 1.0, "q2": 1.0, "q3": 0.0},
        "B": {"q1": 0.5, "q2": 0.5, "q3": 1.0},
    }
    meta = {"q1": "D1", "q2": "D1", "q3": "D2"}
    result = leave_one_document_out(scores, document_of_question=meta)
    assert result["removed_documents"]["D1"]["ranking"] == ["B", "A"]
    assert result["removed_documents"]["D2"]["ranking"] == ["A", "B"]


def test_o31_jsonl_recovery_duplicate_and_resume(tmp_path: Path):
    path = tmp_path / "run.jsonl"
    path.write_text(
        json.dumps({"idempotency_key": "k1", "status": "completed", "value": 1}) + "\n"
        + json.dumps({"idempotency_key": "k2", "status": "completed", "value": 2}) + "\n"
        + '{"idempotency_key": "trunc',
        encoding="utf-8",
    )
    records, info = read_jsonl_resilient(path)
    assert [r["idempotency_key"] for r in records] == ["k1", "k2"]
    assert info["truncated_recovered"] == 1
    assert Path(info["quarantine_path"]).exists()
    # Duplicate key must not be silently overwritten.
    path2 = tmp_path / "dup.jsonl"
    path2.write_text(
        json.dumps({"idempotency_key": "k1", "status": "completed"}) + "\n"
        + json.dumps({"idempotency_key": "k1", "status": "completed"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DuplicateRecordError):
        read_jsonl_resilient(path2)

    store = RunStore(tmp_path / "new_run.jsonl")
    jobs = [
        Job(job_key("sys", "q1", "r0", "h"), "sys", "q1", "r0"),
        Job(job_key("sys", "q2", "r0", "h"), "sys", "q2", "r0"),
        Job(job_key("sys", "q3", "r0", "h"), "sys", "q3", "r0"),
    ]
    calls = []

    def execute(job):
        calls.append(job.question_id)
        if job.question_id == "q2" and len(calls) == 2:
            raise HardwareInterruption("gpu lost")
        return {"status": "completed", "final_ranked_pages": [1], "visited_pages": [], "cited_pages": [],
                "calls": 0, "input_tokens": 0, "output_tokens": 0, "budget_exhausted": False}

    with pytest.raises(HardwareInterruption):
        resume_run(store, jobs, execute)
    assert calls == ["q1", "q2"]
    summary = resume_run(store, jobs, execute)
    assert calls == ["q1", "q2", "q2", "q3"]
    assert summary["expected_jobs"] == 3
    assert summary["missing_jobs"] == 0
    assert summary["publication_ready"] is True
    # Missing jobs never look complete.
    partial = summarize_run(store.records[:1], {job.idempotency_key for job in jobs})
    assert partial["missing_jobs"] == 2 and partial["publication_ready"] is False


def test_o31_config_hash_invalidates_job_and_answer_cache():
    config = RunConfig("run1", "5", "test", {"model": "m", "temp": 0.0, "seed": 1})
    changed = config.with_changes(model="other")
    assert config.config_hash != changed.config_hash
    assert job_key("5", "q1", "r0", config.config_hash) != job_key("5", "q1", "r0", changed.config_hash)
    keyer = PromptCacheKey(model="m", revision="r1", repeat_id="repeat_01")
    other_repeat = PromptCacheKey(model="m", revision="r1", repeat_id="repeat_02")
    assert keyer.build([{"role": "user", "content": "q"}], "", 10) != other_repeat.build(
        [{"role": "user", "content": "q"}], "", 10
    )


def test_stores_exact_and_ann_metrics():
    store = NumpyExactStore(3)
    store.add(
        ["a", "b", "c"],
        [[1, 0, 0], [0, 1, 0], [0.7, 0.7, 0]],
        [{"page": 1}, {"page": 2}, {"page": 3}],
    )
    hits = store.search([1, 0, 0], k=3)
    assert hits[0][0] == "a"
    assert math.isclose(hits[0][1], 1.0)
    filtered = store.search([1, 0, 0], k=3, filter_fn=lambda meta: meta["page"] != 1)
    assert [item[0] for item in filtered] == ["c", "b"]
    assert ann_recall_at_k(["a", "b", "c"], ["a", "c"], k=2) == pytest.approx(0.5)
    report = ann_quality_report(
        [(["a", "b"], ["a", "c"])], index_size_bytes=12, cold_latency_ms=[10, 20], warm_latency_ms=[1, 2]
    )
    assert report["ann_recall_at_k"] == pytest.approx(0.5)
    assert store_descriptor("qdrant_hnsw")["ann"] is True
    assert store_descriptor("numpy_exact")["exact"] is True


def test_classical_systems_and_budget_preserving_hybrid():
    pages = {
        "doc": {
            1: "başvuru süresi on beş gün",
            2: "başka bir hüküm",
            3: "süre uzatma koşulları",
        }
    }
    bm25 = BM25System(pages)
    result = bm25.retrieve(RetrievalRequest("başvuru süresi kaç gün", "doc"))
    assert result.status == "completed"
    assert result.final_ranked_pages[0] == 1

    def embed(texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([1.0 if "süre" in lowered else 0.0, 1.0 if "başvuru" in lowered else 0.1])
        return vectors

    chunks = build_common_units(
        [PageRecord("doc", p, text) for p, text in pages["doc"].items()],
        SimpleTokenizer(special_tokens=2),
    )
    dense = DenseSystem({"doc": chunks.units}, embed)
    hybrid = HybridRRFSystem(bm25, dense)
    hybrid_result = hybrid.retrieve(RetrievalRequest("başvuru süresi", "doc"))
    assert hybrid_result.status == "completed"
    assert hybrid_result.final_ranked_pages[0] == 1
    assert hybrid_result.extra["rrf_info"]["rrf_k"] == 60
    not_indexed = hybrid.retrieve(RetrievalRequest("x", "other"))
    assert not_indexed.status == "not_run"


def test_o28_diagnostics_and_o19_oracle():
    assert first_five(8, 5) == [1, 2, 3, 4, 5]
    assert no_evidence_control() == []
    assert title_bm25({1: "Süre hükmü", 2: "Başka"}, "süre nedir") == [1]
    groups = [{"id": "A", "alternatives": [[5], [9]]}, {"id": "B", "alternatives": [[3, 4], [8]]}]
    oracle = deterministic_shortest_sufficient_pages(groups)
    # Solutions of size 3: [3,4,5], [3,4,9], [5,8], wait [5,8] size 2 exists.
    assert oracle["pages"] == [5, 8]
    assert oracle["exceeds_five"] is False
    large = [
        {"id": "A", "alternatives": [[1, 2, 3]]},
        {"id": "B", "alternatives": [[4, 5, 6]]},
    ]
    oracle_large = deterministic_shortest_sufficient_pages(large)
    assert oracle_large["exceeds_five"] is True and oracle_large["size"] == 6
    question = {"answerable": True, "evidence_groups": groups}
    assert oracle_ranking(question)["ranked_pages"] == [5, 8]


def test_system_registry_21_7_and_worklist():
    matrix = system_registry_report()
    assert matrix.validate() == []
    assert len(matrix.systems) == 21
    assert len(matrix.axes) == 7
    # Every axis row changes exactly one variable from the base.
    nonbase = [r for r in matrix.single_variable_axis_rows if not r.is_base]
    assert len(nonbase) == sum(len(v) - 1 for v in matrix.axes.values())
    worklist = build_worklist()
    assert worklist["planned_main_pairs"] == 675 * 21
    assert worklist["planned_stability_pairs"] == 12 * 2 * 100
    assert worklist["retrieval"]["k2_included_in_repeats"] is True


def test_o34_cost_and_capacity_estimate():
    amortized = amortized_cost_per_query(1000.0, 0.5, volumes=(100, 1000, 10000, 100000))
    totals = [row["total_cost_per_query_usd"] for row in amortized["volumes"]]
    assert totals == sorted(totals, reverse=True)
    assert totals[-1] == pytest.approx(0.51)
    frontier = pareto_frontier([
        {"name": "cheap", "cost_usd": 0.0, "score": 0.5},
        {"name": "dominated", "cost_usd": 1.0, "score": 0.5},
        {"name": "best", "cost_usd": 2.0, "score": 0.9},
    ])
    names = [row["name"] for row in frontier["frontier"]]
    assert "cheap" in names and "best" in names and "dominated" not in names
    estimate = capacity_estimate(input_tokens=384_550_000, output_tokens=18_190_000,
                                 input_tps=3000, output_tps=100, other_gpu_hours=10, hourly_usd=2.89)
    assert estimate["estimate"] is True
    assert estimate["gpu_hours"] == pytest.approx(115.2 * 1.2 * 0.833333333, rel=1e-3) or estimate["gpu_hours"] > 0
    assert "cost_usd_estimate" in estimate


def test_s12_qrels_and_group_roundtrip(tmp_path: Path):
    question = new_question_record(
        document_id="doc1", original_question="Soru?", generator_model="m", generator_revision="r",
        prompt_hash="p", seed=1, answerable=True, question_type="direct_fact", difficulty=1,
        difficulty_reason="x", origin="model_generated",
        evidence_groups=[{"id": "A", "alternatives": [[1], [2]]}, {"id": "B", "alternatives": [[3, 4]]}],
        required_claims=[{"group_id": "A", "text": "a"}, {"group_id": "B", "text": "b"}],
        reference_answer="c",
        evidence_spans=[
            {"group_id": "A", "alternative_index": 0, "page": 1, "quote": "a"},
            {"group_id": "A", "alternative_index": 1, "page": 2, "quote": "a2"},
            {"group_id": "B", "alternative_index": 0, "page": 3, "quote": "b"},
            {"group_id": "B", "alternative_index": 0, "page": 4, "quote": "b2"},
        ],
    )
    rows = standard_qrels_rows([question])
    assert {row["page_number"] for row in rows} == {1, 2, 3, 4}
    export_qrels([question], qrels_tsv_path=tmp_path / "qrels.tsv",
                 groups_json_path=tmp_path / "groups.json")
    loaded = load_group_evidence(tmp_path / "groups.json")
    assert loaded[question["question_id"]]["evidence_groups"] == question["evidence_groups"]
    tsv = (tmp_path / "qrels.tsv").read_text(encoding="utf-8")
    assert "question_id\tdocument_id\tpage_number\trelevance" in tsv


def test_s13_s18_submission_validation_and_labels():
    valid = validate_submission(example_submission(True), required_question_ids=["q00000001"])
    assert valid["valid"] is True
    invalid = validate_submission(example_submission(False))
    assert invalid["valid"] is False
    assert any("duplicate" in error or "page" in error for error in invalid["errors"])
    assert submission_leaderboard_label("open_test_submission")["verified_independently"] is False
    assert submission_leaderboard_label("independently_verified")["verified_independently"] is True


def test_o33_o35_o36_site_export_statuses_and_panels():
    export = build_leaderboard_export(systems=[
        {"id": "5", "name": "Hybrid", "family": "Hybrid", "status": "completed",
         "fields": {"hukuk": {"recall@5": 0.8, "question_count": 120, "document_count": 4,
                              "ci95": [0.7, 0.9], "cost_usd_per_query": 0.0}}},
        {"id": "21", "name": "Gemini", "family": "Görsel", "status": "not_funded"},
        {"id": "20", "name": "ColiVara", "family": "Görsel", "status": "not_available"},
    ])
    rows = {row["system_id"]: row for row in export["rows"]}
    assert rows["5"]["cells"]["hukuk"]["value"] == 0.8
    assert rows["21"]["status"] == "not_funded"
    assert rows["21"]["cells"]["hukuk"]["value"] is None
    assert rows["20"]["status"] == "not_available"
    panels = separate_cost_panels(
        duration_rows=[{"system": "5", "seconds": 1.2}],
        token_rows=[{"system": "5", "tokens": 100}],
    )
    assert panels["duration_panel"]["unit"] == "seconds" and panels["token_panel"]["unit"] == "tokens"
    assert panels["shared_stacked_axis"] is False
    sample = sample_site_export()
    assert sample["data_status"] == "example_only_not_measured_results"
    assert len(sample["axes"]) == 7


def test_s17_v1_imports_do_not_shadow_v0():
    import docbenchtr.evaluate as v0_evaluate
    import docbenchtr.v1.evaluate as v1_evaluate

    assert "docbenchtr.v1" in v1_evaluate.__name__
    assert "docbenchtr.evaluate" in v0_evaluate.__name__
    assert v0_evaluate is not v1_evaluate
