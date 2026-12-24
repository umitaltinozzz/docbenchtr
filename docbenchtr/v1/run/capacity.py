"""Capacity measurement ledger contract (Ö29, Brief §11.1).

Measured records come only from an executed GPU session.  No estimates are
mixed into measured aggregates.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Mapping, Sequence

REQUIRED_CAPACITY_FIELDS = (
    "run_id",
    "timestamp_utc",
    "gpu_name",
    "gpu_memory_gb",
    "model",
    "model_revision",
    "dtype",
    "vllm_version",
    "context_length",
    "max_output_tokens",
    "concurrency",
    "workload_id",
    "stage",
    "question_count",
    "completed_count",
    "failed_count",
    "invalid_output_count",
    "input_tokens",
    "output_tokens",
    "elapsed_seconds",
    "peak_gpu_memory_gb",
    "latencies_ms",
    "cache_state",
    "measured",
)


def validate_capacity_record(record: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_CAPACITY_FIELDS:
        if field not in record:
            errors.append(f"missing field: {field}")
    if record.get("measured") is not True:
        errors.append("capacity record must have measured=true; estimates use capacity_estimate()")
    if record.get("dtype") not in ("bfloat16", "bfloat16_fp16"):
        errors.append("dtype should be bfloat16")
    if record.get("cache_state") not in ("cold", "warm"):
        errors.append("cache_state must be cold or warm")
    for key in ("question_count", "completed_count", "failed_count", "invalid_output_count", "concurrency"):
        value = record.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            errors.append(f"{key} must be a non-negative integer")
    if isinstance(record.get("concurrency"), int) and record.get("concurrency", 0) < 1:
        errors.append("concurrency must be >= 1")
    if record.get("elapsed_seconds", 0) <= 0:
        errors.append("elapsed_seconds must be positive")
    if not isinstance(record.get("latencies_ms"), list):
        errors.append("latencies_ms must be a list")
    return errors


def summarize_capacity_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    measured = [r for r in records if r.get("measured") is True]
    grouped: dict[tuple[str, str, int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in measured:
        grouped[
            (
                str(record["gpu_name"]),
                str(record["stage"]),
                int(record["concurrency"]),
                str(record["cache_state"]),
            )
        ].append(record)
    rows = []
    for (gpu, stage, concurrency, cache_state), items in sorted(grouped.items()):
        completed = sum(int(r["completed_count"]) for r in items)
        failed = sum(int(r["failed_count"]) for r in items)
        invalid = sum(int(r["invalid_output_count"]) for r in items)
        elapsed = sum(float(r["elapsed_seconds"]) for r in items)
        latencies = sorted(float(v) for r in items for v in r["latencies_ms"])
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else None
        rows.append({
            "gpu_name": gpu,
            "stage": stage,
            "concurrency": concurrency,
            "cache_state": cache_state,
            "records": len(items),
            "completed": completed,
            "failed": failed,
            "invalid_outputs": invalid,
            "questions_per_hour": completed / (elapsed / 3600.0) if elapsed > 0 else None,
            "elapsed_seconds": elapsed,
            "latency_ms_median": statistics.median(latencies) if latencies else None,
            "latency_ms_p95": p95,
            "error_rate": (failed + invalid) / (completed + failed + invalid) if (completed + failed + invalid) else None,
            "input_tokens": sum(int(r["input_tokens"]) for r in items),
            "output_tokens": sum(int(r["output_tokens"]) for r in items),
            "peak_gpu_memory_gb": max(float(r["peak_gpu_memory_gb"]) for r in items),
            "measured": True,
            "workloads": sorted({str(r["workload_id"]) for r in items}),
        })
    return {
        "measured": bool(records),
        "source": "executed GPU capacity ledger records",
        "record_count": len(records),
        "valid_measured_count": len(measured),
        "rows": rows,
        "note": "Only measured=true records are aggregated; estimates are reported separately.",
    }


def card_comparison_guard(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare cards only if the exact same workload_id and settings are used."""
    by_workload: dict[str, set[str]] = defaultdict(set)
    for record in records:
        by_workload[str(record["workload_id"])].add(str(record["gpu_name"]))
    comparable = {
        workload: sorted(cards)
        for workload, cards in sorted(by_workload.items())
        if len(cards) > 1
    }
    return {
        "comparable_workloads": comparable,
        "rule": "card speed comparisons require the same workload_id and matching model/context/output settings",
    }
