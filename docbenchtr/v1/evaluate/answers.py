"""Answer-layer metrics and evidence-conditioned tables (Ö17, Ö18, Ö35)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence


def answer_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate answer outcomes without counting technical errors as correct rejection.

    Each row: question_id, answerable, verdict in {correct, partial, wrong, abstain},
    technical_error bool.
    """
    answerable = [r for r in rows if r.get("answerable", True)]
    unanswerable = [r for r in rows if not r.get("answerable", True)]
    technical = [r for r in rows if r.get("technical_error")]
    correct = sum(1 for r in answerable if not r.get("technical_error") and r.get("verdict") == "correct")
    partial = sum(1 for r in answerable if not r.get("technical_error") and r.get("verdict") == "partial")
    wrong = sum(1 for r in answerable if not r.get("technical_error") and r.get("verdict") == "wrong")
    false_rejections = sum(
        1 for r in answerable
        if not r.get("technical_error") and r.get("verdict") == "abstain"
    )
    answered = correct + partial + wrong
    correct_rejections = sum(
        1 for r in unanswerable
        if not r.get("technical_error") and r.get("verdict") == "abstain"
    )
    unanswerable_answered = sum(
        1 for r in unanswerable
        if not r.get("technical_error") and r.get("verdict") != "abstain"
    )
    answerable_technical = sum(1 for r in answerable if r.get("technical_error"))
    unanswerable_technical = sum(1 for r in unanswerable if r.get("technical_error"))
    return {
        "counts": {
            "answerable": len(answerable),
            "unanswerable": len(unanswerable),
            "technical_errors_total": len(technical),
            "answerable_technical_errors": answerable_technical,
            "unanswerable_technical_errors": unanswerable_technical,
        },
        "correct": correct,
        "partial": partial,
        "wrong": wrong,
        "answered": answered,
        "false_rejections": false_rejections,
        "correct_rejections": correct_rejections,
        "unanswerable_answered": unanswerable_answered,
        "primary_correct_rate": correct / len(answerable) if answerable else None,
        "answered_accuracy": correct / answered if answered else None,
        "coverage": answered / len(answerable) if answerable else None,
        "false_rejection_rate": false_rejections / len(answerable) if answerable else None,
        "correct_rejection_rate": correct_rejections / len(unanswerable) if unanswerable else None,
        "overall_decision_accuracy": (
            (correct + correct_rejections) / len(rows) if rows else None
        ),
        "notes": [
            "technical errors never count as correct rejections",
            "primary metric is exact-correct rate on answerable questions",
        ],
    }


def evidence_condition_table(
    rows: Sequence[Mapping[str, Any]],
    conditions: Sequence[str] = ("none", "partial", "full", "oracle", "no_document"),
) -> dict[str, Any]:
    """Tally answer outcomes per evidence condition (AS6, Ö35)."""
    table: dict[str, dict[str, int]] = {
        condition: {
            "correct": 0, "partial": 0, "wrong": 0, "abstain": 0, "technical_error": 0,
        }
        for condition in conditions
    }
    for row in rows:
        condition = str(row.get("evidence_condition", "none"))
        if condition not in table:
            table[condition] = {
                "correct": 0, "partial": 0, "wrong": 0, "abstain": 0, "technical_error": 0,
            }
        if row.get("technical_error"):
            table[condition]["technical_error"] += 1
        else:
            verdict = str(row.get("verdict", "abstain"))
            if verdict not in table[condition]:
                verdict = "wrong"
            table[condition][verdict] += 1
    return {"schema": "evidence-condition-outcomes-v1", "rows": table}
