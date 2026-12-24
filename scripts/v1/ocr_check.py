"""Two-page transcription diagnostic. Not a corpus accuracy estimate."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "d28d5eb69ffb0579621432248d0ef3cf4b6a2bd96ed37d6932e0ea15096107b7"
FOLDERS = {
    "tesseract": "sample-12",
    "paddleocr": "sample-12",
    "docling": "sample-10-11-12-13-14",
    "pdftotext_ocr_base": "full",
    "tika": "full",
}


def normalize(text):
    text = re.sub(r"(?m)^[| :\-]{4,}$", " ", text)
    text = re.sub(r"(?m)^#+ ", "", text)
    return " ".join(unicodedata.normalize("NFC", text.replace("|", " ")).split())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def score(reference, text):
    ref, hyp = normalize(reference), normalize(text)
    targets = reference.splitlines()
    # Rows with values, excluding grouping headings, footnotes and footer.
    rows = [
        s[2:]
        for s in targets[5:40]
        if s.startswith(("- ", ". "))
        and s[2:]
        not in {
            "Soğutma şekline göre istenen anma güç değerleri",
            "Sıcaklık artışları",
            "Anma gerilimleri",
            "Kademe gerilimleri",
            "En yüksek sistem gerilimleri",
        }
    ]
    found = [
        s
        for s in rows
        if re.search(r"(?<!\w)" + re.escape(normalize(s)) + r"(?!\w|[.,]\d)", hyp)
    ]
    return dict(
        cer=distance(ref, hyp) / len(ref),
        wer=distance(ref.split(), hyp.split()) / len(ref.split()),
        exact_row_phrases=len(found),
        row_count=len(rows),
        missing=[s for s in rows if s not in found],
    )


def scan():
    code = "H04_ALT_TBMM_ARCHIVE"
    source = "74811c4aff86ca1869b29e5077543f4c72df1f514d3ab1cb61238cf23589e864"
    ref = normalize((ROOT / "tests/v1/fixtures/h04_p1_visible.txt").read_text("utf8"))
    scores = {}
    for engine in ("tesseract", "paddleocr"):
        base = ROOT / "data/processed/extraction-v1" / engine / "sample-1-13-31"
        raw = (base / (code + ".json")).read_bytes()
        meta = json.loads((base / (code + ".meta.json")).read_bytes())
        if (
            meta["source_sha256"] != source
            or meta["sha256"] != hashlib.sha256(raw).hexdigest()
            or meta["engine"] != engine
        ):
            raise ValueError(engine)
        (page,) = [p for p in json.loads(raw) if p["page_number"] == 1]
        hyp = normalize(page["text"])
        scores[engine] = dict(
            cer=distance(ref, hyp) / len(ref),
            wer=distance(ref.split(), hyp.split()) / len(ref.split()),
        )
        print(code, engine, scores[engine])
    return dict(source=source, physical_page=1, scores=scores)


def main():
    ref = (ROOT / "tests/v1/fixtures/m04_p12_visible.txt").read_text("utf8")
    scores = {}
    for engine, folder in FOLDERS.items():
        base = ROOT / "data/processed/extraction-v1" / engine / folder
        raw = (base / "M04.json").read_bytes()
        meta = json.loads((base / "M04.meta.json").read_bytes())
        if (
            meta["source_sha256"] != SOURCE
            or meta["sha256"] != hashlib.sha256(raw).hexdigest()
            or meta["engine"] != engine
        ):
            raise ValueError(engine)
        (page,) = [p for p in json.loads(raw) if p["page_number"] == 12]
        s = score(ref, page["text"])
        scores[engine] = s
        print(
            engine,
            round(s["cer"], 4),
            round(s["wer"], 4),
            s["exact_row_phrases"],
            s["row_count"],
        )
    out = ROOT / "report/out/extraction/ocr_check.json"
    out.write_text(
        json.dumps(
            dict(
                scanned=scan(),
                source=SOURCE,
                physical_page=12,
                reference="AI visual transcription, unaudited",
                scores=scores,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
