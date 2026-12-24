"""Offline extraction and coverage audit. No questions, model API or benchmark scores."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docbenchtr.v1.corpus.extraction import (  # noqa: E402
    EXTRACTION_ENGINES,
    extract_document_with_engine,
    probe_extraction_engine,
)
from docbenchtr.v1.corpus.pages import ExtractionConfig  # noqa: E402


def read(path):
    return json.loads(path.read_bytes())


def process(src, engine, numbers, out):
    code = src["code"]
    if src.get("pilot_overlap"):
        item = next(
            x
            for x in read(ROOT / "data/sources.json")
            if x["document_id"] == src["document_id"]
        )
        pdf = ROOT / "data/raw" / item["filename"]
    else:
        pdf = ROOT / "data/v1/raw" / (code + ".pdf")
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != src["sha256"]:
        raise ValueError(f"{code} PDF hash mismatch")
    start = time.perf_counter()
    cfg = ExtractionConfig(name=engine)
    # Avoid PDFBox heap exhaustion on the MEB statistics file.
    tika_batch = 16 if engine == "tika" and code == "ALT_E_MEB" else 0
    records = extract_document_with_engine(
        pdf,
        src["document_id"],
        engine,
        config=cfg,
        page_numbers=numbers,
        tika_batch_size=tika_batch,
    )
    expected = numbers if numbers else list(range(1, src["pdf_page_count"] + 1))
    if [r.page_number for r in records] != expected:
        raise ValueError("page count/order mismatch")
    dest = out / (code + ".json")
    data = json.dumps([r.to_dict() for r in records], ensure_ascii=False).encode()
    dest.write_bytes(data)
    return dict(
        code=code,
        source_sha256=src["sha256"],
        sha256=hashlib.sha256(data).hexdigest(),
        engine=engine,
        seconds=round(time.perf_counter() - start, 3),
        pages=len(records),
        empty=[r.page_number for r in records if not r.text],
        ocr_attempts=sum(r.ocr_applied for r in records),
        characters=sum(len(r.text) for r in records),
        config=cfg.as_dict(),
        tika_batch_size=tika_batch,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=EXTRACTION_ENGINES)
    parser.add_argument("--code")
    parser.add_argument("--pages", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.pages and not args.code:
        parser.error("select a document first")
    if not probe_extraction_engine(args.engine)["available"]:
        raise SystemExit(str(probe_extraction_engine(args.engine)))
    sources = [
        x
        for x in read(ROOT / "data/v1/sources.json")
        if not args.code or x["code"] == args.code
    ]
    if not sources:
        parser.error("unknown code")
    out = (
        ROOT
        / "data/processed/extraction-v1"
        / args.engine
        / ("full" if not args.pages else "sample-" + "-".join(map(str, args.pages)))
    )
    out.mkdir(parents=True, exist_ok=True)
    for x in sources:
        meta = out / (x["code"] + ".meta.json")
        payload = out / (x["code"] + ".json")
        if args.resume and meta.exists() and payload.exists():
            previous = read(meta)
            if (
                previous["source_sha256"] == x["sha256"]
                and previous["sha256"]
                == hashlib.sha256(payload.read_bytes()).hexdigest()
                and previous["config"] == ExtractionConfig(name=args.engine).as_dict()
            ):
                continue
        result = process(x, args.engine, args.pages, out)
        (out / (x["code"] + ".meta.json")).write_text(
            json.dumps(result, indent=2), encoding="utf8"
        )
        print(
            x["code"],
            result["pages"],
            len(result["empty"]),
            result["seconds"],
            flush=True,
        )


if __name__ == "__main__":
    main()
