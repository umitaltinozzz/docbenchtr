"""Total cost model: planning scenarios vs measured A100 capacity ledger.

Rules:
* Estimates are always labelled ``estimate=True`` and never presented as measured.
* ``compute_total_cost_from_measurements`` returns ``complete=False`` until every
  required workload stage has measured throughput/token rows.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from .cost import capacity_estimate


def planning_reference_scenarios() -> dict[str, Any]:
    """Audit §6 planning rows (not measured) with reference hourly prices."""
    scenario = {
        "estimate": True,
        "not_measured": True,
        "source": "docs/plan/V1-DENETIM-RAPORU.md §6 Ö29 planning assumptions",
        "input_tokens": 384_550_000,
        "output_tokens": 18_190_000,
        "cards": [],
        "excluded": [
            "question generation", "two blind annotators", "adjudicator",
            "answer judge", "Gemini/other external APIs", "storage/transfer",
            "human time", "visual image processing and Colab interruptions",
        ],
    }
    rows = [
        ("A100 40GB", 3000, 100, 10, None, "Colab usage unit dependent; no purchase approval"),
        ("H100 PCIe 80GB", 6000, 200, 7, 2.89, "Runpod reference price seen 17 Dec 2026"),
        ("H200 141GB", 7000, 240, 6, 5.29, "Runpod reference price seen 17 Dec 2026"),
    ]
    for name, in_tps, out_tps, other_hours, price, note in rows:
        for load_label, load in (("low", 0.65), ("medium", 1.0), ("high", 1.6)):
            calc = capacity_estimate(
                input_tokens=scenario["input_tokens"],
                output_tokens=scenario["output_tokens"],
                input_tps=in_tps,
                output_tps=out_tps,
                other_gpu_hours=other_hours,
                load_factor=load,
                hourly_usd=price,
            )
            scenario["cards"].append({
                "card": name,
                "load": load_label,
                "gpu_hours_estimate": calc["gpu_hours"],
                "cost_usd_estimate": calc.get("cost_usd_estimate"),
                "hourly_usd_reference": price,
                "note": note,
            })
    return scenario


def compute_total_cost_from_measurements(
    *,
    measurements: Sequence[Mapping[str, Any]],
    jobs_by_stage: Mapping[str, int],
    stage_for_gpu_job: Mapping[str, Mapping[str, Any]],
    gpu_hourly_usd: float,
    cpu_cost_usd: float | None = None,
    api_cost_usd: float | None = None,
    extra_costs: Mapping[str, float] | None = None,
    overhead: float = 1.20,
    concurrency: int = 1,
    cache_state: str = "warm",
    applied_job_reduction: int = 0,
) -> dict[str, Any]:
    """Compute total cost from measured capacity rows.

    Parameters
    ----------
    measurements:
        Capacity ledger rows produced by an executed GPU session.
    jobs_by_stage:
        Planned GPU workload counts by stage bucket.
    stage_for_gpu_job:
        For each stage bucket: ``{"measured_stage": str, "input_tokens_per_job": int,
        "output_tokens_per_job": int, "gpu_jobs": int}``.  Alternatively, provide
        ``"queries_per_hour"`` measured directly for that bucket.
    """
    if not measurements:
        return {
            "complete": False,
            "basis": "no_measurements",
            "total_usd": None,
            "missing": ["measured capacity ledger rows"],
        }
    valid = [
        r for r in measurements
        if r.get("measured") is True
        and int(r.get("concurrency", 1)) == concurrency
        and str(r.get("cache_state", "warm")) == cache_state
    ]
    if not valid:
        return {
            "complete": False,
            "basis": "no_measurements_for_selection",
            "total_usd": None,
            "missing": [f"measured rows for concurrency={concurrency}, cache_state={cache_state}"],
        }
    by_stage: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in valid:
        by_stage[str(row["stage"])].append(row)
    missing: list[str] = []
    stage_rows: list[dict[str, Any]] = []
    total_gpu_hours = 0.0
    for stage, spec in stage_for_gpu_job.items():
        jobs = int(spec.get("gpu_jobs", jobs_by_stage.get(stage, 0)))
        jobs = max(0, jobs - int(applied_job_reduction)) if jobs else 0
        measured_stage = str(spec["measured_stage"])
        candidates = by_stage.get(measured_stage, [])
        if not candidates:
            missing.append(f"stage:{stage} (measured_stage={measured_stage})")
            continue
        if "queries_per_hour" in spec:
            qph = float(spec["queries_per_hour"])
            gpu_hours = overhead * jobs / qph if qph > 0 else None
        else:
            input_per_job = float(spec["input_tokens_per_job"])
            output_per_job = float(spec["output_tokens_per_job"])
            elapsed = sum(float(r["elapsed_seconds"]) for r in candidates)
            in_tokens = sum(float(r["input_tokens"]) for r in candidates)
            out_tokens = sum(float(r["output_tokens"]) for r in candidates)
            if elapsed <= 0 or in_tokens <= 0 or out_tokens <= 0:
                missing.append(f"stage:{stage} missing token throughput in measured rows")
                continue
            input_tps = in_tokens / elapsed
            output_tps = out_tokens / elapsed
            gpu_hours = overhead * jobs * (
                input_per_job / input_tps + output_per_job / output_tps
            ) / 3600.0
        total_gpu_hours += gpu_hours
        stage_rows.append({
            "stage": stage,
            "gpu_jobs": jobs,
            "measured_stage": measured_stage,
            "gpu_hours": gpu_hours,
            "measured_rows": len(candidates),
        })
    if missing:
        return {
            "complete": False,
            "basis": "measured_capacity_partial",
            "total_usd": None,
            "missing": missing,
            "gpu_hours_partial": total_gpu_hours,
            "stage_rows": stage_rows,
        }
    gpu_cost = total_gpu_hours * float(gpu_hourly_usd)
    extras = {k: float(v) for k, v in (extra_costs or {}).items()}
    components = {
        "gpu_usd": gpu_cost,
        "cpu_usd": None if cpu_cost_usd is None else float(cpu_cost_usd),
        "api_usd": None if api_cost_usd is None else float(api_cost_usd),
        "extra_usd": sum(extras.values()),
        "extras": extras,
    }
    missing_cost_inputs = [
        name for name in ("cpu_usd", "api_usd") if components[name] is None
    ]
    total = gpu_cost + components["extra_usd"]
    if not missing_cost_inputs:
        total += components["cpu_usd"] + components["api_usd"]
    return {
        "complete": len(missing_cost_inputs) == 0,
        "basis": "measured_capacity_ledger",
        "estimate": False,
        "selected": {"concurrency": concurrency, "cache_state": cache_state, "overhead": overhead},
        "gpu_hours": total_gpu_hours,
        "components": components,
        "stage_rows": stage_rows,
        "total_usd": total if len(missing_cost_inputs) == 0 else None,
        "total_usd_excluding_missing_cost_inputs": total if missing_cost_inputs else None,
        "missing_cost_inputs": missing_cost_inputs,
        "gpu_hourly_usd": gpu_hourly_usd,
    }
