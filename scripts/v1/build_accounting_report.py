"""Write the 47,625-job resource/cache plan and cost model pending measurement."""
from __future__ import annotations

import json
from pathlib import Path

from docbenchtr.v1.report.accounting import build_cache_plan, build_resource_distribution
from docbenchtr.v1.report.cost_model import planning_reference_scenarios


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = root / "data" / "v1" / "reports" / "accounting_and_cache_plan.json"
    payload = {
        "resource_distribution": build_resource_distribution(),
        "cache_plan": build_cache_plan(),
        "cost_model": {
            "pending_measurement": True,
            "required_inputs_after_gpu_ledger": [
                "measured capacity ledger rows for each GPU stage",
                "actual GPU hourly price / Colab credit cost",
                "CPU execution cost (local/self-hosted or zero if included)",
                "Gemini Embedding 2 API price and paid-tier approval status",
                "external answer-judge / generator / annotator / adjudicator costs",
                "storage, transfer and human-review costs",
            ],
            "formula": "GPU_hours x GPU_price + CPU_cost + API_cost + external_costs",
            "refuses_measured_claim_until": "capacity ledger contains measured=true rows for all required stages",
            "planning_scenario_estimate_only": planning_reference_scenarios(),
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dist = payload["resource_distribution"]
    cache = payload["cache_plan"]
    print(json.dumps({
        "out": str(out),
        "planned_job_total": dist["planned_job_total"],
        "primary_resource_totals": dist["primary_resource_totals"],
        "already_deduplicated_before_count": cache["already_deduplicated_before_count"]["jobs_removed"],
        "conditional_dedupe_inside": cache["conditional_exact_config_dedupe_inside_count"]["total_reducible_jobs_if_verified"],
        "embedding_subcalls_saved": cache["embedding_vector_cache"]["subcalls_saved"],
        "effective_job_total_if_verified": cache["conditional_exact_config_dedupe_inside_count"]["effective_job_total_if_verified"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
