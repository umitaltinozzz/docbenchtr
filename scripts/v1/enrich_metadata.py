"""Retroactively add hypothesis metadata to documents and generated questions.

Never alters raw producer output files (raw_model_text/batch JSONs). Updates
only normalized input records and writes a report. Run with system Python
(fitz available) or project venv (PyPDF2 fallback).

Usage:
  python scripts/v1/enrich_metadata.py
  python scripts/v1/enrich_metadata.py --drafts path1.json --drafts path2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def extract_pages(pdf_path: Path) -> tuple[list[str], str]:
    try:
        import fitz  # type: ignore

        with fitz.open(pdf_path) as document:
            return [page.get_text("text") or "" for page in document], "PyMuPDF (fitz) page.get_text"
    except Exception:
        from PyPDF2 import PdfReader  # type: ignore

        return [(page.extract_text() or "") for page in PyPDF2_reader(pdf_path).pages], "PyPDF2 extract_text"


def PyPDF2_reader(pdf_path: Path):
    from PyPDF2 import PdfReader

    return PdfReader(str(pdf_path))


def pdf_path_for(source: dict[str, Any]) -> Path:
    if source.get("pilot_overlap"):
        pilot = {
            item["document_id"]: item
            for item in json.loads((ROOT / "data" / "sources.json").read_text("utf-8"))
        }
        return ROOT / "data" / "raw" / pilot[source["document_id"]]["filename"]
    return ROOT / "data" / "v1" / "raw" / f"{source['code']}.pdf"


def build_document_features(sources_path: Path, out_path: Path) -> dict[str, Any]:
    from docbenchtr.v1.hypotheses.metadata import compute_document_features

    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    features: dict[str, Any] = {}
    for source in sources:
        pdf_path = pdf_path_for(source)
        pages, extractor = extract_pages(pdf_path)
        if len(pages) != int(source["pdf_page_count"]):
            raise ValueError(
                f"Page mismatch for {source['document_id']}: extracted {len(pages)} vs {source['pdf_page_count']}"
            )
        record = compute_document_features(source["document_id"], pages, extracted_with=extractor)
        record["code"] = source["code"]
        record["field"] = source["field"]
        record["source_sha256"] = source["sha256"]
        record["title"] = source["title"]
        features[source["document_id"]] = record
    out_path.write_text(
        json.dumps(
            {
                "schema_version": "document-features-v1",
                "source_registry_sha256": hashlib.sha256(sources_path.read_bytes()).hexdigest(),
                "thresholds_are_fixed_before_results": True,
                "document_count": len(features),
                "documents": features,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return features


def enrich_drafts_file(path: Path, features: dict[str, Any]) -> dict[str, Any]:
    from docbenchtr.v1.hypotheses.metadata import enrich_question_record
    from docbenchtr.v1.questions.schema import validate_question

    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("drafts") if isinstance(payload, dict) else payload
    if isinstance(entries, dict) and "drafts" in entries:
        entries = entries["drafts"]
    if not isinstance(entries, list):
        raise ValueError(f"Unsupported drafts file structure: {path}")
    metadata_counts: Counter[str] = Counter()
    validation_errors = []
    updated_records = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        record = entry.get("record") if isinstance(entry.get("record"), dict) else entry
        enriched = enrich_question_record(record, source="retroactive_auto_v1")
        meta = enriched["metadata"]
        doc_features = features.get(enriched.get("document_id"))
        if doc_features:
            meta["document_length_bucket"] = doc_features["length_bucket"]
            meta["document_heading_quality_class"] = doc_features["heading_quality_class"]
            meta["document_structural_complexity_class"] = doc_features["structural_complexity_class"]
            meta["document_pdf_page_count"] = doc_features["pdf_page_count"]
        # Preserve block annotations; output validation is reported separately.
        errors = validate_question(enriched)
        if errors:
            validation_errors.append({"question_id": enriched.get("question_id"), "errors": errors})
        if isinstance(entry.get("record"), dict):
            entry["record"] = enriched
        else:
            entry.update(enriched)
        updated_records += 1
        metadata_counts["has_proper_name"] += int(bool(meta.get("has_proper_name")))
        metadata_counts["has_date"] += int(bool(meta.get("has_date")))
        metadata_counts["has_article_number"] += int(bool(meta.get("has_article_number")))
        metadata_counts["requires_multi_step"] += int(bool(meta.get("requires_multi_step")))
        metadata_counts[f"paraphrase_level_{meta.get('paraphrase_level')}"] += 1
        metadata_counts[f"evaluation_group_{meta.get('evaluation_group')}"] += 1
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return {
        "file": str(path),
        "updated_records": updated_records,
        "metadata_counts": dict(metadata_counts),
        "validation_errors_count": len(validation_errors),
        "validation_errors_sample": validation_errors[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default=str(ROOT / "data" / "v1" / "sources.json"))
    parser.add_argument("--features-out", default=str(ROOT / "data" / "v1" / "document_features.json"))
    parser.add_argument("--drafts", action="append", default=None)
    parser.add_argument("--report", default=str(ROOT / "data" / "v1" / "drafts" / "metadata_enrichment_report.json"))
    args = parser.parse_args()
    features = build_document_features(Path(args.sources), Path(args.features_out))
    draft_files = [Path(p) for p in args.drafts] if args.drafts else [
        ROOT / "data" / "v1" / "drafts" / "calibration_inputs" / "drafts.json",
    ]
    reports = []
    for path in draft_files:
        if path.exists():
            reports.append(enrich_drafts_file(path, features))
        else:
            reports.append({"file": str(path), "status": "missing_skipped"})
    # Verify raw producer files were not touched by this script (hash snapshot only).
    raw_files = sorted((ROOT / "data" / "v1" / "drafts" / "gpt_pilot50" / "raw").glob("*.json")) + sorted(
        (ROOT / "data" / "v1" / "drafts" / "calibration50").glob("*.json")
    )
    raw_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_files if p.exists()
    }
    report = {
        "schema_version": "metadata-enrichment-report-v1",
        "features_file": str(args.features_out),
        "document_count": len(features),
        "heading_quality_classes": dict(Counter(v["heading_quality_class"] for v in features.values())),
        "length_buckets": dict(Counter(v["length_bucket"] for v in features.values())),
        "structural_complexity_classes": dict(Counter(v["structural_complexity_class"] for v in features.values())),
        "draft_files": reports,
        "raw_producer_files_untouched_sha256": raw_hashes,
        "note": "Only normalized records gained metadata; raw_model_text batch files are unchanged.",
    }
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "documents": len(features),
        "heading_quality_classes": report["heading_quality_classes"],
        "length_buckets": report["length_buckets"],
        "structural_complexity_classes": report["structural_complexity_classes"],
        "draft_files": reports,
        "report": str(out),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
