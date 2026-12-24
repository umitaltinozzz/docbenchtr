"""Build the v1 corpus source registry from the measured candidate manifest.

Default selection is Recommendation A from docs/research/corpus-verification.md.
It writes data/v1/sources.json only when the selection is explicitly approved
via --write; otherwise it writes data/v1/sources_draft.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Technical selection (17 Dec 2026): Recommendation A with two scan replacements
# (M03_ALT_BTK6G -> SCAN2_M_ITU_TEZI; ALT_E_KAYSERI -> SCAN2_E_MEB_SURA8).
# This keeps Borçlar Kanunu, 4 documents per field, page targets, and gives two
# genuinely textless scans (H04_ALT_TBMM_ARCHIVE + SCAN2_M_ITU_TEZI) plus one
# OCR-layer visual scan (SCAN2_E_MEB_SURA8).
RECOMMENDATION_A_NEW = [
    "H03_ALT_MEVZUAT", "H04_ALT_TBMM_ARCHIVE",
    "S01", "S02", "S03", "S04",
    "F01_ALT_ARCHIVE", "F02_ALT_SBB_ARCHIVE", "F03_ALT_SAYISTAY", "F04_ALT_ARCHIVE",
    "ALT_E_MEB", "E03", "SCAN2_E_MEB_SURA8",
    "M_ALT_TARIM_SU", "M02", "SCAN2_M_ITU_TEZI", "M04",
]

SCAN2_FAMILY = {
    "SCAN2_M_ITU_TEZI": "akademik_tez",
    "SCAN2_E_MEB_SURA8": "kurul_raporu",
}
FIELD_ID_ALIASES = {
    "hukuk": "hukuk",
    "sağlık": "saglik",
    "saglik": "saglik",
    "finans": "finans",
    "eğitim": "egitim",
    "egitim": "egitim",
    "mühendislik": "muhendislik",
    "muhendislik": "muhendislik",
}

EXISTING = [
    {"code": "H01", "document_id": "kvkk_6698", "field": "hukuk", "institution": "TBMM / Mevzuat Bilgi Sistemi (2020 arşiv kopyası)", "family": "mevzuat", "structure_flags": ["headings", "plain_text"]},
    {"code": "H02", "document_id": "tuketicinin_korunmasi_6502", "field": "hukuk", "institution": "T.C. Ticaret Bakanlığı", "family": "mevzuat", "structure_flags": ["headings", "plain_text", "tables"]},
    {"code": "E01", "document_id": "yuksekogretim_2547", "field": "egitim", "institution": "YÖKAK / Mevzuat Bilgi Sistemi", "family": "mevzuat", "structure_flags": ["headings", "plain_text"]},
]


def existing_records() -> list[dict]:
    sources = json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))
    by_id = {item["document_id"]: item for item in sources}
    records = []
    for spec in EXISTING:
        source = by_id[spec["document_id"]]
        records.append({
            "document_id": spec["document_id"],
            "code": spec["code"],
            "field": spec["field"],
            "title": source["title"],
            "institution": spec["institution"],
            "family": spec["family"],
            "language": "tr",
            "source_url": source["source_url"],
            "final_url": source["downloaded_from"],
            "sha256": source["sha256"],
            "bytes": source["bytes"],
            "pdf_page_count": source["pdf_page_count"],
            "text_extractor": source["text_extractor"],
            "extraction_config": "pdftotext_ocr_base",
            "text_page_count": source["text_page_count"],
            "pages_zero_text": source["pdf_page_count"] - source["text_page_count"],
            "pages_with_tables": None,
            "pages_with_figures": None,
            "pages_with_formulas": None,
            "headings_detected": None,
            "heading_density": None,
            "likely_scanned": False,
            "scan_verified_by_image": False,
            "structure_flags": spec["structure_flags"],
            "publication_date": None,
            "period": None,
            "version": "v0 pilot snapshot (unchanged)",
            "distribution_note": source.get("license_note", ""),
            "retrieved_at": None,
            "pilot_overlap": True,
            "notes": "v0 pilot document preserved as-is; new v1 questions must not reuse pilot evidence clusters.",
        })
    return records


def new_records(codes: list[str]) -> list[dict]:
    manifest = json.loads((ROOT / "data" / "v1" / "candidates_manifest.json").read_text(encoding="utf-8"))
    by_code = {item["code"]: item for item in manifest["candidates"]}
    scan2_path = ROOT / "data" / "v1" / "scan2_manifest.json"
    if scan2_path.exists():
        scan2 = json.loads(scan2_path.read_text(encoding="utf-8"))
        for item in scan2.get("candidates", []):
            if item.get("sha256") and item.get("pdf_page_count"):
                by_code[item["code"]] = {**item, "status": "downloaded"}
    records = []
    for code in codes:
        if code not in by_code:
            raise KeyError(f"Candidate code not found in manifest: {code}")
        item = by_code[code]
        if item.get("status") != "downloaded" or not item.get("sha256"):
            raise ValueError(f"Candidate {code} is not a measured downloaded PDF")
        flags = []
        if item.get("headings_detected"):
            flags.append("headings")
        if item.get("tables_detected_pages"):
            flags.append("tables")
        if item.get("formula_like_pages"):
            flags.append("figures_formulas")
        if item.get("likely_scanned") or item.get("scan_verified_by_image"):
            flags.append("scanned")
        if item.get("text_page_count"):
            flags.append("plain_text")
        pages = int(item["pdf_page_count"])
        records.append({
            "document_id": code.lower(),
            "code": code,
            "field": FIELD_ID_ALIASES.get(str(item["field"]), str(item["field"])),
            "title": item["title"],
            "institution": item.get("institution") or "",
            "family": item.get("document_family") or SCAN2_FAMILY.get(code) or "diger",
            "language": "tr",
            "source_url": item["source_url"],
            "final_url": item["final_url"],
            "sha256": item["sha256"],
            "bytes": item["bytes"],
            "pdf_page_count": pages,
            "text_extractor": "PyMuPDF (fitz) page.get_text",
            "extraction_config": "pdftotext_ocr_base",
            "text_page_count": item.get("text_page_count"),
            "pages_zero_text": item.get("pages_zero_text"),
            "pages_with_tables": item.get("tables_detected_pages"),
            "pages_with_figures": item.get("formula_like_pages"),
            "pages_with_formulas": item.get("formula_like_pages"),
            "headings_detected": item.get("headings_detected"),
            "heading_density": (
                item["headings_detected"] / pages if isinstance(item.get("headings_detected"), int) and pages else None
            ),
            "likely_scanned": bool(item.get("likely_scanned")),
            "scan_verified_by_image": bool(item.get("scan_verified_by_image")),
            "structure_flags": flags,
            "publication_date": None,
            "period": item.get("publication_period"),
            "version": item.get("version"),
            "distribution_note": item.get("distribution_note") or "",
            "retrieved_at": item.get("accessed_date"),
            "pilot_overlap": False,
            "notes": item.get("notes") or "",
            "scan_verification_note": item.get("scan_verification_note"),
            "language_note": item.get("language_note"),
        })
    return records


def build(codes: list[str] | None = None) -> list[dict]:
    codes = codes or RECOMMENDATION_A_NEW
    if len(codes) != 17:
        raise ValueError(f"Expected 17 new documents, got {len(codes)}")
    records = existing_records() + new_records(codes)
    fields: dict[str, int] = {}
    for record in records:
        fields[record["field"]] = fields.get(record["field"], 0) + 1
    if set(fields.values()) != {4}:
        raise ValueError(f"Each field must have 4 documents; got {fields}")
    pages = sum(r["pdf_page_count"] for r in records)
    new_pages = sum(r["pdf_page_count"] for r in records if not r["pilot_overlap"])
    if not (2500 <= pages <= 4000) or not (2000 <= new_pages <= 3500):
        raise ValueError(f"Page totals outside plan range: total={pages}, new={new_pages}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codes", default=None, help="Comma-separated new candidate codes")
    parser.add_argument("--write", action="store_true", help="Write final data/v1/sources.json (owner approval)")
    args = parser.parse_args()
    codes = [c.strip() for c in args.codes.split(",") if c.strip()] if args.codes else None
    records = build(codes)
    from docbenchtr.v1.corpus.model import validate_corpus

    errors = validate_corpus(records)
    if errors:
        raise SystemExit("Validation errors: " + "; ".join(errors[:10]))
    out = ROOT / "data" / "v1" / ("sources.json" if args.write else "sources_draft.json")
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "documents": len(records),
        "new_documents": sum(1 for r in records if not r["pilot_overlap"]),
        "total_pages": sum(r["pdf_page_count"] for r in records),
        "new_pages": sum(r["pdf_page_count"] for r in records if not r["pilot_overlap"]),
        "scanned_confirmed": [r["code"] for r in records if r["scan_verified_by_image"]],
        "fields": {f: sum(1 for r in records if r["field"] == f) for f in sorted({r["field"] for r in records})},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
