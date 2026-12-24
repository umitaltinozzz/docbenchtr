"""Worklist and cost-bucket planning contract (PROTOKOL §3, Ö29)."""
from __future__ import annotations

from docbenchtr.v1.protocol import BASE_CONFIGURATION
from docbenchtr.v1.run.planning import build_experiment_plan, unique_single_variable_configs


def test_experiment_plan_counts_and_deduplication():
    plan = build_experiment_plan()
    assert plan["planning_only"] is True
    assert plan["system_main_jobs"] == 21 * 675
    assert plan["stability_online_system_count"] == 12
    assert plan["stability_extra_jobs"] == 12 * 2 * 100
    assert plan["base_shared_with_hybrid_system"] is True
    assert plan["standard_answer_inputs"] == 23 * 675
    configs = unique_single_variable_configs()
    assert configs[0]["id"] == "base"
    assert len(configs) == 1 + sum(len(v) - 1 for v in plan["axes"].values())
    # Every extra config differs from base in exactly one axis.
    for config in configs[1:]:
        changed = [k for k in plan["axes"] if config["config"][k] != BASE_CONFIGURATION[k]]
        assert len(changed) == 1
    assert plan["axis_extra_jobs"] == (len(configs) - 1) * 675
    assert plan["cost_buckets"]["separate_external"]["items"]
