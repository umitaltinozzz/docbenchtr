"""Export index inputs without text from fully white pages. Keep raw files intact."""

import hashlib
import json
import sys
from extraction_report import BASE, ROOT, OUT, load_verified

sys.path.insert(0, str(ROOT))
from docbenchtr.v1.corpus.pages import extract_page_metadata  # noqa: E402


def visible_pages(source, engine, row):
    pages = load_verified(source, engine)
    if (row["code"], row["sha256"], row["pages"]) != (
        source["code"],
        source["sha256"],
        len(pages),
    ):
        raise ValueError("Visibility audit does not match source")
    for n in row["white"]:
        if not 1 <= n <= len(pages):
            raise ValueError("Invalid blank page number")
        if pages[n - 1]["text"]:
            pages[n - 1].update(
                text="", text_source="empty", structure=extract_page_metadata(n, "")
            )
    return pages


def main():
    audit = json.loads((OUT / "visible_pages.json").read_bytes())
    sources = json.loads((ROOT / "data/v1/sources.json").read_bytes())
    dest = BASE / "visible"
    manifest = []
    for source, row in zip(sources, audit, strict=True):
        for engine in ("pdftotext_ocr_base", "tika"):
            pages = visible_pages(source, engine, row)
            payload = json.dumps(pages, ensure_ascii=False).encode()
            folder = dest / engine
            folder.mkdir(parents=True, exist_ok=True)
            (folder / (source["code"] + ".json")).write_bytes(payload)
            manifest.append(
                dict(
                    code=source["code"],
                    engine=engine,
                    pages=len(pages),
                    white=row["white"],
                    nonempty=sum(bool(p["text"].strip()) for p in pages),
                    source_sha256=source["sha256"],
                    sha256=hashlib.sha256(payload).hexdigest(),
                )
            )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    for engine in sorted({m["engine"] for m in manifest}):
        print(engine, sum(m["nonempty"] for m in manifest if m["engine"] == engine))


if __name__ == "__main__":
    main()
