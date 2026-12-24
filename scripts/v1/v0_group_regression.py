"""Read-only re-scoring of saved v0 pilot rankings with v1 grouped evidence (K1)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "v1" / "reports" / "v0_group_regression.json"


def groups_from_question(question: dict, expanded: bool = False) -> list[dict]:
    equivalent = question.get("equivalent_pages") or {}
    groups = []
    for page in question["source_pages"]:
        alternatives = [[int(page)]]
        if expanded:
            alternatives = [[int(page)]] + [
                [int(extra)] for extra in equivalent.get(str(page), [])
            ]
        groups.append({"id": f"P{page}", "alternatives": alternatives})
    return groups


def main() -> None:
    from docbenchtr.v1.evaluate.evidence import score_evidence

    questions = {
        q["question_id"]: q
        for q in json.loads((ROOT / "data" / "pilot_questions.json").read_text(encoding="utf-8"))
    }
    rows = json.loads((ROOT / "results" / "per_query.json").read_text(encoding="utf-8"))
    max_abs_old_new = 0.0
    compared = 0
    new_scores = []
    for row in rows:
        question = questions[row["question_id"]]
        status = row.get("status")
        ranked = row.get("ranked_pages") or []
        old_original = row.get("recall@5")
        if status == "not_run":
            continue
        if status == "failed":
            new_primary = 0.0
        else:
            new_primary = score_evidence(ranked, groups_from_question(question))["recall@5"]
        compared += 1
        if old_original is not None:
            max_abs_old_new = max(max_abs_old_new, abs(float(old_original) - float(new_primary)))
        expanded = score_evidence(ranked, groups_from_question(question, expanded=True))
        new_scores.append({
            "method": row["method"],
            "question_id": row["question_id"],
            "status": status,
            "v0_recall@5": old_original,
            "v1_group_recall@5": new_primary,
            "v1_expanded_recall@5": expanded["recall@5"],
            "v1_ndcg_group@10": expanded["ndcg_group@10"],
            "v1_complete@5": expanded["complete@5"],
            "v1_rr@10": expanded["rr@10"],
        })
    methods = sorted({r["method"] for r in new_scores})
    per_method = {}
    for method in methods:
        subset = [r for r in new_scores if r["method"] == method]
        per_method[method] = {
            "rows": len(subset),
            "v0_recall@5_mean": sum(float(r["v0_recall@5"] or 0) for r in subset) / len(subset),
            "v1_group_recall@5_mean": sum(float(r["v1_group_recall@5"]) for r in subset) / len(subset),
            "v1_expanded_recall@5_mean": sum(float(r["v1_expanded_recall@5"]) for r in subset) / len(subset),
            "v1_complete@5_mean": sum(float(r["v1_complete@5"]) for r in subset) / len(subset),
        }
    report = {
        "measurement": True,
        "source": "results/per_query.json (v0 pilot saved rankings, read-only)",
        "compared_rows": compared,
        "max_abs_difference_v0_vs_v1_original": max_abs_old_new,
        "equivalence_original": max_abs_old_new < 1e-12,
        "unique_documents": sorted({q["document_id"] for q in questions.values()}),
        "question_count": len(questions),
        "per_method": per_method,
        "note": "New scoring uses grouped evidence; expanded groups keep v0 equivalent pages as alternatives within one provision. v0 files were not modified.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
