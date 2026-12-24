"""Measure E5 token limits and window coverage on the v0 pilot pages (K3).

Run with the project venv: .venv\\Scripts\\python.exe scripts\\v1\\audit_e5_v0.py
Reads data/processed/pages.jsonl only; writes data/v1/reports/e5_truncation_audit.json.
"""
from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "data" / "processed" / "pages.jsonl"
OUT = ROOT / "data" / "v1" / "reports" / "e5_truncation_audit.json"


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from docbenchtr.v1.embed import E5Tokenizer, truncation_audit
    from docbenchtr.v1.protocol import E5_MAX_TOKENS, EMBEDDING_MODEL, EMBEDDING_REVISION

    pages = [
        json.loads(line)
        for line in PAGES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tokenizer = E5Tokenizer(EMBEDDING_MODEL, EMBEDDING_REVISION)
    full_counts = []
    content_counts = []
    for page in pages:
        text = page.get("text", "")
        full_counts.append(tokenizer.count("passage: " + text))
        content_counts.append(len(tokenizer.encode(text)))
    audit = truncation_audit(tokenizer, [p.get("text", "") for p in pages])
    report = {
        "measurement": True,
        "source": "data/processed/pages.jsonl (v0 pilot, 3 PDFs / 500 pages; regression evidence only)",
        "embedding_model": EMBEDDING_MODEL,
        "embedding_revision": EMBEDDING_REVISION,
        "tokenizer_class": type(tokenizer._tokenizer).__name__,
        "pages": len(pages),
        "count_definition": "special tokens + 'passage: ' prefix + text tokens",
        "pages_over_512": audit["texts_over_limit"],
        "median_full_tokens": statistics.median(full_counts),
        "max_full_tokens": max(full_counts),
        "min_full_tokens": min(full_counts),
        "median_content_tokens": statistics.median(content_counts),
        "max_content_tokens": max(content_counts),
        "over_limit_token_share": audit["over_limit_token_share"],
        "window_audit": audit,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "pages", "pages_over_512", "median_full_tokens", "max_full_tokens",
        "over_limit_token_share",
    )}, ensure_ascii=False))
    w = report["window_audit"]
    print(json.dumps({
        "window_count": w["window_count"],
        "texts_over_limit": w["texts_over_limit"],
        "clipped_tokens": w["clipped_tokens"],
        "uncovered_tokens": w["uncovered_tokens"],
        "last_token_covered_all": w["last_token_covered_all"],
    }))


if __name__ == "__main__":
    main()
