"""Site/content export contracts and status-aware leaderboard rows (Ö33-Ö36)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..protocol import FIELD_IDS, SYSTEM_STATUSES

SITE_EXPORT_VERSION = "docbenchtr-site-v1"
APPLICABILITY_STATES = ("applicable", "not_available", "not_funded", "failed", "not_run", "out_of_scope")


def build_leaderboard_export(
    *,
    systems: Sequence[Mapping[str, Any]],
    fields: Sequence[str] = FIELD_IDS,
) -> dict[str, Any]:
    """Five field columns + overall + cost; failed/not-run/out-of-scope separate."""
    rows = []
    for system in systems:
        status = str(system.get("status", "not_run"))
        if status not in SYSTEM_STATUSES and status not in APPLICABILITY_STATES:
            raise ValueError(f"Unknown system status: {status}")
        if status not in SYSTEM_STATUSES:
            # allow not_run/out_of_scope only via explicit extension
            if status not in ("not_run", "out_of_scope"):
                raise ValueError(f"Unknown status: {status}")
        cells: dict[str, Any] = {}
        for field in fields:
            field_data = (system.get("fields") or {}).get(field)
            if field_data is None:
                cells[field] = {
                    "status": "not_run" if status == "not_run" else status,
                    "value": None,
                    "question_count": 0,
                    "document_count": 0,
                    "uncertainty": None,
                    "applicability": "not_applicable" if status != "not_run" else "pending",
                }
            else:
                cells[field] = {
                    "status": field_data.get("status", "completed"),
                    "value": field_data.get("recall@5"),
                    "cost_usd_per_query": field_data.get("cost_usd_per_query"),
                    "question_count": field_data.get("question_count", 0),
                    "document_count": field_data.get("document_count", 0),
                    "uncertainty": field_data.get("ci95"),
                    "applicability": field_data.get("applicability", "applicable"),
                }
        rows.append({
            "system_id": system.get("id"),
            "system": system.get("name"),
            "family": system.get("family"),
            "status": status,
            "cells": cells,
            "overall": system.get("overall"),
            "cost": system.get("cost"),
            "failure_or_scope_note": system.get("note"),
        })
    return {
        "schema_version": SITE_EXPORT_VERSION,
        "columns": {"fields": list(fields), "extras": ["overall", "cost"]},
        "rows": rows,
        "status_legend": {
            "applicable": "measured under common conditions",
            "not_available": "system/service unavailable; not a zero score",
            "not_funded": "budget not approved; not a zero score",
            "failed": "attempted and failed",
            "not_run": "not run yet",
            "out_of_scope": "separate reference or out of main family",
        },
    }


def separate_cost_panels(
    *,
    duration_rows: Sequence[Mapping[str, Any]],
    token_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Duration and token counts must not share a stacked axis (S15)."""
    return {
        "duration_panel": {
            "unit": "seconds",
            "rows": [dict(row) for row in duration_rows],
        },
        "token_panel": {
            "unit": "tokens",
            "rows": [dict(row) for row in token_rows],
        },
        "shared_stacked_axis": False,
    }


def sample_site_export() -> dict[str, Any]:
    """Small schema example for the site contract, clearly marked as example data."""
    return {
        "schema_version": SITE_EXPORT_VERSION,
        "data_status": "example_only_not_measured_results",
        "dataset_stats": {
            "documents": 20,
            "fields": 5,
            "questions_target": 750,
            "questions_measured": None,
        },
        "leaderboard": build_leaderboard_export(
            systems=[{
                "id": "5",
                "name": "Hybrid (RRF)",
                "family": "Hybrid search",
                "status": "not_run",
                "fields": {},
                "overall": None,
                "cost": None,
            }]
        ),
        "axes": [
            {"axis": axis, "variants": [], "data_status": "pending"}
            for axis in ("extraction", "chunking", "embedding", "store", "query", "postprocessing", "metadata")
        ],
        "breakdowns": [],
        "cost_points": [],
        "question_explorer": {
            "schema": "question_id -> per-system top5 pages, evidence alternatives, page image path",
            "items": [],
        },
    }
