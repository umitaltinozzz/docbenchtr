"""Write the v1 experiment worklist and cost-bucket plan (no runs)."""
from __future__ import annotations

import json
from pathlib import Path

from docbenchtr.v1.protocol import protocol_snapshot
from docbenchtr.v1.run.planning import build_experiment_plan
from docbenchtr.v1.run.engine import compute_config_hash


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = root / "data" / "v1" / "reports" / "experiment_plan.json"
    plan = build_experiment_plan()
    plan["protocol_snapshot_hash"] = compute_config_hash(protocol_snapshot())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "system_main_jobs": plan["system_main_jobs"],
        "stability_extra_jobs": plan["stability_extra_jobs"],
        "axis_extra_jobs": plan["axis_extra_jobs"],
        "axis_config_count_total": plan["axis_config_count_total"],
        "standard_answer_inputs": plan["standard_answer_inputs"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
