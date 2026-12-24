"""Cost amortization, Pareto frontier and planning capacity formula (Ö29, Ö34)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def amortized_cost_per_query(
    index_cost_usd: float,
    online_cost_usd: float,
    *,
    volumes: Sequence[int] = (100, 1_000, 10_000, 100_000),
) -> dict[str, Any]:
    if index_cost_usd < 0 or online_cost_usd < 0:
        raise ValueError("Costs must be non-negative")
    rows = []
    for volume in volumes:
        if volume <= 0:
            raise ValueError("Volume must be positive")
        index_share = index_cost_usd / volume
        rows.append({
            "volume": int(volume),
            "index_cost_per_query_usd": index_share,
            "online_cost_per_query_usd": float(online_cost_usd),
            "total_cost_per_query_usd": index_share + float(online_cost_usd),
        })
    return {
        "index_cost_usd": float(index_cost_usd),
        "online_cost_usd": float(online_cost_usd),
        "volumes": rows,
        "formula": "index_cost / volume + online_cost",
        "zero_token_systems_preserved": online_cost_usd == 0,
    }


def pareto_frontier(
    points: Sequence[Mapping[str, Any]],
    *,
    cost_key: str = "cost_usd",
    score_key: str = "score",
) -> dict[str, Any]:
    """Return non-dominated points (lower cost, higher score) including zero-cost rows."""
    cleaned = []
    for point in points:
        cost = float(point[cost_key])
        score = float(point[score_key])
        cleaned.append({**point, cost_key: cost, score_key: score})
    frontier = []
    for candidate in cleaned:
        dominated = False
        for other in cleaned:
            if other is candidate:
                continue
            if (
                other[cost_key] <= candidate[cost_key]
                and other[score_key] >= candidate[score_key]
                and (
                    other[cost_key] < candidate[cost_key]
                    or other[score_key] > candidate[score_key]
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    frontier.sort(key=lambda p: (p[cost_key], -p[score_key], str(p.get("name", ""))))
    return {
        "frontier": frontier,
        "n_points": len(cleaned),
        "n_frontier": len(frontier),
        "all_points_included": len(frontier) >= 1 if cleaned else True,
    }


def capacity_estimate(
    *,
    input_tokens: int,
    output_tokens: int,
    input_tps: float,
    output_tps: float,
    other_gpu_hours: float = 0.0,
    load_factor: float = 1.0,
    overhead: float = 1.20,
    hourly_usd: float | None = None,
) -> dict[str, Any]:
    """Planning scenario only: estimated GPU hours from token counts and speeds.

    These outputs are marked as estimates; they are not measurements.
    """
    if input_tps <= 0 or output_tps <= 0:
        raise ValueError("Token throughput must be positive")
    gpu_hours = overhead * (
        load_factor * (input_tokens / input_tps + output_tokens / output_tps) / 3600.0
        + other_gpu_hours
    )
    result: dict[str, Any] = {
        "estimate": True,
        "unit": "GPU-hours",
        "gpu_hours": gpu_hours,
        "load_factor": load_factor,
        "overhead_factor": overhead,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "input_tps_planning": input_tps,
        "output_tps_planning": output_tps,
        "other_gpu_hours": other_gpu_hours,
        "formula": "overhead * (load * (input/input_tps + output/output_tps)/3600 + other_gpu_hours)",
    }
    if hourly_usd is not None:
        result["cost_usd_estimate"] = gpu_hours * hourly_usd
        result["hourly_usd_reference"] = hourly_usd
    return result
