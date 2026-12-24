"""47,625-job resource/cache accounting and measured cost model."""
from __future__ import annotations

import pytest

from docbenchtr.v1.report.accounting import (
    PLANNED_JOB_TOTAL,
    build_cache_plan,
    build_resource_distribution,
)
from docbenchtr.v1.report.cost_model import (
    compute_total_cost_from_measurements,
    planning_reference_scenarios,
)


def test_resource_distribution_sums_to_47625():
    dist = build_resource_distribution()
    assert dist["planned_job_total"] == PLANNED_JOB_TOTAL == 47_625
    assert dist["primary_resource_totals"] == {
        "cpu": 14_175,
        "gpu": 32_775,
        "api": 675,
    }
    assert sum(dist["primary_resource_totals"].values()) == 47_625
    assert sum(dist["gpu_stages"].values()) == 32_775
    assert sum(dist["cpu_stages"].values()) == 14_175
    assert dist["api_stages"]["system_21_gemini_embedding_2_query"] == 675


def test_cache_plan_counts():
    cache = build_cache_plan()
    assert cache["already_deduplicated_before_count"]["jobs_removed"] == 675
    assert cache["already_deduplicated_before_count"]["would_have_been_total"] == 48_300
    cond = cache["conditional_exact_config_dedupe_inside_count"]
    assert cond["retrieval_jobs_reused"] == 675
    assert cond["answer_jobs_reused"] == 675
    assert cond["total_reducible_jobs_if_verified"] == 1_350
    assert cond["effective_job_total_if_verified"] == 46_275
    emb = cache["embedding_vector_cache"]
    assert emb["job_consumers"] == 24_550
    assert emb["max_unique_query_vectors"] == 675
    assert emb["subcalls_saved"] == 23_875
    assert cache["stability_repeat_cache_rule"]["jobs"] == 2_400
    assert cache["data_dependent_answer_cache"]["total_answer_inputs"] == 15_525
    assert cache["data_dependent_answer_cache"]["measured_savings"] is None
    assert cache["one_time_axis_index_build_cache"]["vector_index_builds_reused"] == 13


def test_cost_model_refuses_estimate_without_measurements():
    result = compute_total_cost_from_measurements(
        measurements=[],
        jobs_by_stage={"answer": 100},
        stage_for_gpu_job={"answer": {"measured_stage": "answer", "input_tokens_per_job": 100, "output_tokens_per_job": 10}},
        gpu_hourly_usd=2.89,
        cpu_cost_usd=0.0, api_cost_usd=0.0,
    )
    assert result["complete"] is False
    assert result["total_usd"] is None
    assert result["basis"] == "no_measurements"


def test_cost_model_from_measured_ledger_and_missing_stage():
    measured = [{
        "measured": True, "stage": "answer", "concurrency": 1, "cache_state": "warm",
        "elapsed_seconds": 10.0, "input_tokens": 60_000, "output_tokens": 1_000,
        "completed_count": 10, "failed_count": 0,
    }]
    spec = {
        "answer": {
            "measured_stage": "answer",
            "input_tokens_per_job": 1_000,
            "output_tokens_per_job": 500,
            "gpu_jobs": 10,
        }
    }
    result = compute_total_cost_from_measurements(
        measurements=measured,
        jobs_by_stage={"answer": 10},
        stage_for_gpu_job=spec,
        gpu_hourly_usd=2.89,
        cpu_cost_usd=5.0,
        api_cost_usd=1.0,
        extra_costs={"judge": 2.0},
        overhead=1.2,
    )
    assert result["complete"] is True
    assert result["estimate"] is False
    expected_hours = 1.2 * 10 * (1000 / 6000 + 500 / 100) / 3600
    assert result["gpu_hours"] == pytest.approx(expected_hours)
    assert result["components"]["gpu_usd"] == pytest.approx(expected_hours * 2.89)
    assert result["total_usd"] == pytest.approx(expected_hours * 2.89 + 5.0 + 1.0 + 2.0)
    incomplete = compute_total_cost_from_measurements(
        measurements=measured,
        jobs_by_stage={"answer": 10, "retrieval": 10},
        stage_for_gpu_job={
            **spec,
            "retrieval": {"measured_stage": "agent", "input_tokens_per_job": 10, "output_tokens_per_job": 5, "gpu_jobs": 10},
        },
        gpu_hourly_usd=2.89, cpu_cost_usd=0.0, api_cost_usd=0.0,
    )
    assert incomplete["complete"] is False
    assert incomplete["total_usd"] is None
    assert any("retrieval" in item for item in incomplete["missing"])


def test_planning_scenarios_are_labeled_estimates():
    scenario = planning_reference_scenarios()
    assert scenario["estimate"] is True
    assert scenario["not_measured"] is True
    assert len(scenario["cards"]) == 9
    assert all("gpu_hours_estimate" in row for row in scenario["cards"])
