"""Plan per-document candidate sampling without calling a question generator."""

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docbenchtr.v1.protocol import (  # noqa: E402
    FIELD_IDS,
    TYPE_TARGETS,
    TOTAL_QUESTIONS,
    DOCUMENTS_PER_FIELD,
    QUESTIONS_PER_FIELD,
)
from docbenchtr.v1.questions.sampling import allocate_sqrt_quotas  # noqa: E402


def read(p):
    return json.loads(p.read_bytes())


def quotas(sources):
    result = {}
    for f in FIELD_IDS:
        docs = {
            s["document_id"]: s["pdf_page_count"] for s in sources if s["field"] == f
        }
        if len(docs) != DOCUMENTS_PER_FIELD:
            raise ValueError(f"Invalid source count for {f}")
        result.update(allocate_sqrt_quotas(docs))
    if len(result) != len(sources) or sum(result.values()) != TOTAL_QUESTIONS:
        raise ValueError("quota mismatch")
    return result


def candidates(rows, excluded, seed):
    # Position strata interleaved to avoid oversampling introductory pages.
    strata = [[] for _ in range(5)]
    rng = random.Random(seed)
    for n, r in enumerate(rows, 1):
        if r["page_number"] != n:
            raise ValueError("bad page mapping")
        if n not in excluded and r["text"].strip():
            strata[(n - 1) * 5 // len(rows)].append(n)
    for group in strata:
        rng.shuffle(group)
    return [
        group[k]
        for k in range(max(map(len, strata)))
        for group in strata
        if k < len(group)
    ]


def plan():
    sources = read(ROOT / "data/v1/sources.json")
    target = quotas(sources)
    pilot = read(ROOT / "data/pilot_questions.json")
    out = []
    base = ROOT / "data/processed/extraction-v1/pdftotext_ocr_base/full"
    for s in sources:
        doc = s["document_id"]
        meta = read(base / (s["code"] + ".meta.json"))
        blob = (base / (s["code"] + ".json")).read_bytes()
        if (
            hashlib.sha256(blob).hexdigest() != meta["sha256"]
            or meta["source_sha256"] != s["sha256"]
        ):
            raise ValueError(doc)
        pages = json.loads(blob)
        if len(pages) != s["pdf_page_count"] or any(
            x["document_id"] != doc for x in pages
        ):
            raise ValueError(doc)
        excluded = set()
        for q in pilot:
            if q["document_id"] == doc:
                excluded.update(q["source_pages"])
                for v in q.get("equivalent_pages", {}).values():
                    excluded.update(v)
        pool = candidates(pages, excluded, "20261218-" + doc)
        out.append(
            dict(
                code=s["code"],
                document_id=doc,
                field=s["field"],
                pages=len(pages),
                target=target[doc],
                source_sha256=s["sha256"],
                text_sha256=meta["sha256"],
                pilot_pages=sorted(excluded),
                candidate_pages=pool,
                review_capacity=len(pool) < target[doc],
                table_hints=[n for n in pool if pages[n - 1]["structure"].get("table")],
                figure_hints=[
                    n for n in pool if pages[n - 1]["structure"].get("figure")
                ],
            )
        )
    return dict(
        planning_only=True,
        generated=0,
        quota_per_field=QUESTIONS_PER_FIELD,
        acceptance_checkpoint=150,
        targets_total_dev_test=TYPE_TARGETS,
        requires=[
            "paired_calibration",
            "owner_approval",
            "deduplicate_against_prior_drafts",
            "visual_verification_for_tables",
        ],
        documents=out,
    )


if __name__ == "__main__":
    data = plan()
    dest = ROOT / "data/v1/drafts/production_plan.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    print(
        [(d["code"], d["target"], len(d["candidate_pages"])) for d in data["documents"]]
    )
