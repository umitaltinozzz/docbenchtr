"""Validate an actual blind review export. Never overwrite agent decisions."""

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docbenchtr.v1.report.human_review import apply_human_review_decision

BASE = ROOT / "data/v1/annotation_pilot/hakem_750_v06"
OUT = BASE / "sonuclar"


def read(p):
    return json.loads(p.read_bytes())


def validate(payload, sample, counts):
    expected = {x["question_id"]: x for x in sample["selected"]}
    if payload.get(
        "schema_version"
    ) != "docbenchtr-human-review-decisions-v1" or payload.get("total_items") != len(
        expected
    ):
        raise ValueError("Wrong review packet")
    decisions = {}
    for item in payload["decisions"]:
        k = item["question_id"]
        if (
            k not in expected
            or k in decisions
            or k != item["packet_item_id"]
            or item["item_id"] != k
        ):
            raise ValueError("Unknown or duplicate ID")
        if (
            item["decided_by"] != "human:Umit"
            or item["is_human_review"] is not True
            or item["agent_labels_mutated"] is not False
            or item["source"] != "human_review_screen"
        ):
            raise ValueError("Invalid reviewer")
        datetime.fromisoformat(item["decided_at"].replace("Z", "+00:00"))
        if (
            item["stratum"] != expected[k]["stratum"]
            or bool(item["evidence_pages"]) != item["answerable"]
        ):
            raise ValueError("Stratum or evidence mismatch")
        if any(
            item["human_audit"].get(f) != item[f]
            for f in (
                "question_id",
                "packet_item_id",
                "decision",
                "answerable",
                "evidence_pages",
                "evidence_sufficiency",
                "note",
                "decided_at",
                "decided_by",
            )
        ):
            raise ValueError("Inconsistent audit fields")
        decisions[k] = apply_human_review_decision(
            k,
            item["decision"],
            item["answerable"],
            item["evidence_pages"],
            item["evidence_sufficiency"],
            item["note"],
            item["decided_at"],
            decided_by=item["decided_by"],
            page_count=counts[k],
        )
    if payload["decided_count"] != len(decisions) or sorted(
        payload["pending_item_ids"]
    ) != sorted(expected.keys() - decisions.keys()):
        raise ValueError("Inconsistent counts")
    return decisions


def main(path):
    sample = read(OUT / "orneklem.json")
    records = {r["question_id"]: r for r in read(OUT / "aday_v06/records.json")}
    sizes = {
        s["document_id"]: s["pdf_page_count"]
        for s in read(ROOT / "data/v1/sources.json")
    }
    counts = {k: sizes[r["document_id"]] for k, r in records.items()}
    raw = path.read_bytes()
    decisions = validate(json.loads(raw), sample, counts)
    weights = {s["question_id"]: s["weight"] for s in sample["selected"]}
    original = {
        p.stem: read(p)
        for sub in ("kararlar", "incele")
        for p in (BASE / "calisma" / sub).glob("*.json")
    }
    mismatch = [
        k
        for k, h in decisions.items()
        if original[k]["local_check"] in ("accept", "edit", "reject")
        and original[k]["decision"] != h["decision"]
    ]
    missing = [
        k
        for k in decisions
        if original[k]["local_check"] not in ("accept", "edit", "reject")
    ]
    flagged = [
        k
        for k, h in decisions.items()
        if h["decision"] != "accept"
        or records[k]["question"] != records[k]["original_question"]
        or h["answerable"] != records[k]["answerable"]
        or h["evidence_sufficiency"] in ("partial", "insufficient")
        or (
            h["answerable"]
            and not all(
                any(set(alt) <= set(h["evidence_pages"]) for alt in g["alternatives"])
                for g in records[k]["evidence_groups"]
            )
        )
    ]
    summary = dict(
        count=len(decisions),
        decisions=Counter(h["decision"] for h in decisions.values()),
        review_ids=flagged,
        original_disagreements=mismatch,
        original_unresolved=missing,
        frozen=False,
    )
    if len(decisions) == 100:
        total = sum(weights.values())
        if abs(total - 750) > 1e-5:
            raise ValueError("Invalid weights")
        summary["weighted_original_edit_or_reject_rate"] = (
            sum(weights[k] for k, h in decisions.items() if h["decision"] != "accept")
            / total
        )
        comparable = total - sum(weights[k] for k in missing)
        summary["weighted_decision_disagreement_comparable_only"] = (
            sum(weights[k] for k in mismatch) / comparable if comparable else None
        )
    digest = hashlib.sha256(raw).hexdigest()
    dest = OUT / ("audit_" + digest[:16] + ".json")
    dest.write_text(
        json.dumps(
            dict(summary=summary, decisions=decisions, source_sha256=digest),
            ensure_ascii=False,
            indent=2,
        ),
        "utf8",
    )
    print(dest, len(decisions))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
