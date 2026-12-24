"""Experiment worklist, deduplication and cost buckets (PROTOKOL §3, Ö29)."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from ..protocol import (
    AXES,
    BASE_CONFIGURATION,
    K2_SYSTEM_ID,
    STABILITY_EXTRA_REPEATS,
    STABILITY_SUBSET_TOTAL,
    SYSTEM_SPECS,
    SUPPLEMENTARY_EXTRACTION_CONFIGS,
    TEST_QUESTIONS,
)


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def unique_single_variable_configs() -> list[dict[str, Any]]:
    """All seven-axis configurations (base + one changed axis at a time)."""
    configs = [{"id": "base", "axis": "base", "variant": "base", "config": dict(BASE_CONFIGURATION)}]
    seen = {_hash(BASE_CONFIGURATION)}
    for axis, variants in AXES.items():
        for variant in variants:
            config = dict(BASE_CONFIGURATION)
            config[axis] = variant
            digest = _hash(config)
            if digest in seen:
                continue
            seen.add(digest)
            configs.append({"id": f"{axis}:{variant}", "axis": axis, "variant": variant, "config": config})
    return configs


def build_experiment_plan(
    *,
    test_questions: int = TEST_QUESTIONS,
    dev_questions: int = 75,
    extra_repeats: int = STABILITY_EXTRA_REPEATS,
    stability_questions: int = STABILITY_SUBSET_TOTAL,
) -> dict[str, Any]:
    systems = [
        {
            "id": spec.id,
            "name": spec.name,
            "group": spec.group,
            "online_llm": spec.online_llm,
            "status": "not_run",
        }
        for spec in SYSTEM_SPECS
    ]
    online_systems = [s for s in systems if s["online_llm"] or s["id"] == K2_SYSTEM_ID]
    # Unique ids include repeat and split so identical config/inputs are not duplicated.
    system_jobs = {
        f"system:{s['id']}|split=test|q={i}|repeat=main"
        for s in systems for i in range(test_questions)
    }
    stability_jobs = {
        f"system:{s['id']}|split=stability|q={i}|repeat={r}"
        for s in online_systems
        for r in range(1, extra_repeats + 1)
        for i in range(stability_questions)
    }
    configs = unique_single_variable_configs()
    base_config = next(c for c in configs if c["id"] == "base")
    axis_extra_configs = [c for c in configs if c["id"] != "base"]
    # Axis jobs are keyed by config hash so a repeated config reuses one result.
    axis_jobs = {
        f"axis-config:{_hash(c['config'])}|split=test|q={i}"
        for c in axis_extra_configs for i in range(test_questions)
    }
    base_system_jobs = {
        f"system:5|split=test|q={i}|repeat=main" for i in range(test_questions)
    }
    shared_base = {
        f"axis-config:{_hash(base_config['config'])}|split=test|q={i}"
        for i in range(test_questions)
    }
    # Standard answer inputs: 21 systems + oracle + no-evidence control.
    answer_inputs = (len(systems) + 2) * test_questions
    judge_inputs = answer_inputs  # one judge input per answer under the external judge
    cost_buckets = {
        "retrieval_online_llm": {
            "planning_estimate": True,
            "note": "Audit §6 planning scenario; replace with measured capacity ledger before final budget.",
            "source": "V1-DENETIM-RAPORU.md §6 Ö29",
            "input_tokens_plan": 105_000_000 + 43_750_000 + 52_500_000,
            "output_tokens_plan": 5_250_000 + 1_750_000 + 175_000,
        },
        "axis_and_answer": {
            "planning_estimate": True,
            "input_tokens_plan": 16_200_000 + 62_100_000,
            "output_tokens_plan": 810_000 + 3_105_000,
        },
        "index_builds": {
            "planning_estimate": True,
            "input_tokens_plan": 30_000_000 + 5_000_000 + 10_000_000 + 60_000_000,
            "output_tokens_plan": 5_000_000 + 500_000 + 1_000_000 + 600_000,
        },
        "separate_external": {
            "note": "Question generation, 2 annotators, adjudicator, answer judge, storage, visual API and human time are budgeted outside the single-backbone GPU estimate.",
            "items": [
                "generator A (subscription/API)",
                "blind annotators B and C (2 x accepted+rejected drafts)",
                "disagreement adjudicator",
                "answer judge per answer input",
                "visual systems 19-21",
                "storage, transfer and human review time",
            ],
        },
    }
    return {
        "planning_only": True,
        "note": "Worklist counts and token buckets are plans, not measured results or purchase approvals.",
        "system_count": len(systems),
        "supplementary_extraction": [
            {"engine": name, "config": {**BASE_CONFIGURATION, "extraction": name},
             "status": "not_run", "included_in_primary_totals": False,
             "max_extra_retrieval_jobs": test_questions}
            for name in SUPPLEMENTARY_EXTRACTION_CONFIGS
        ],
        "axes": {axis: list(variants) for axis, variants in AXES.items()},
        "axis_config_count_total": len(configs),
        "axis_config_count_extra_over_base": len(axis_extra_configs),
        "systems": systems,
        "dev_questions": dev_questions,
        "test_questions": test_questions,
        "system_main_jobs": len(system_jobs),
        "stability_extra_jobs": len(stability_jobs),
        "stability_online_system_count": len(online_systems),
        "axis_extra_jobs": len(axis_jobs),
        "base_shared_with_hybrid_system": len(shared_base) == len(base_system_jobs),
        "deduplicated_retrieval_jobs_total": len(system_jobs) + len(stability_jobs) + len(axis_jobs),
        "standard_answer_inputs": answer_inputs,
        "judge_inputs_estimate": judge_inputs,
        "cost_buckets": cost_buckets,
        "dedupe_rule": "job key = config/input hash + split + question_id + repeat; identical config/input results reused once",
    }
