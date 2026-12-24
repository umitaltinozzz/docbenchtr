"""Standard qrels plus group JSON export/roundtrip (S12)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..evaluate.evidence import normalize_evidence_groups


def standard_qrels_rows(questions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Flatten grouped gold to page-level qrels rows (lossy, for compatibility)."""
    rows: list[dict[str, Any]] = []
    for question in questions:
        if not question.get("answerable", True):
            continue
        pages = sorted({
            int(page)
            for group in question.get("evidence_groups") or []
            for alternative in group.get("alternatives") or []
            for page in alternative
        })
        for page in pages:
            rows.append({
                "question_id": question["question_id"],
                "document_id": question["document_id"],
                "page_number": page,
                "relevance": 1,
            })
    return rows


def export_qrels(
    questions: Sequence[Mapping[str, Any]],
    *,
    qrels_tsv_path: str | Path,
    groups_json_path: str | Path,
) -> dict[str, Any]:
    rows = standard_qrels_rows(questions)
    tsv = Path(qrels_tsv_path)
    tsv.parent.mkdir(parents=True, exist_ok=True)
    with tsv.open("w", encoding="utf-8", newline="\n") as output:
        output.write("question_id\tdocument_id\tpage_number\trelevance\n")
        for row in rows:
            output.write(
                f"{row['question_id']}\t{row['document_id']}\t{row['page_number']}\t{row['relevance']}\n"
            )
    groups_payload = {
        "schema_version": "docbenchtr-groups-v1",
        "note": "Standard qrels are flattened; this JSON preserves alternatives and required groups.",
        "questions": {
            question["question_id"]: {
                "document_id": question["document_id"],
                "answerable": bool(question.get("answerable", True)),
                "evidence_groups": (
                    normalize_evidence_groups(question.get("evidence_groups") or [])
                    if question.get("answerable", True)
                    else []
                ),
            }
            for question in questions
        },
    }
    groups_path = Path(groups_json_path)
    groups_path.parent.mkdir(parents=True, exist_ok=True)
    groups_path.write_text(
        json.dumps(groups_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "qrels_rows": len(rows),
        "qrels_path": str(tsv),
        "groups_path": str(groups_path),
    }


def load_group_evidence(groups_json_path: str | Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(Path(groups_json_path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != "docbenchtr-groups-v1":
        raise ValueError("Unknown groups JSON schema version")
    result = {}
    for qid, item in payload["questions"].items():
        groups = item.get("evidence_groups") or []
        if groups:
            groups = normalize_evidence_groups(groups)
        result[qid] = {
            "answerable": bool(item["answerable"]),
            "document_id": item["document_id"],
            "evidence_groups": groups,
        }
    return result
