"""Small external diagnostic on TurkishOCR-Bench. Not the official TOB metric."""

import hashlib
from collections import Counter
import urllib.parse
import json
import re
import time
import urllib.request
from html import unescape
from pathlib import Path
from statistics import mean
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report/out/tob"
REV = "21ddad539033040d797fa3954601209a2e43eecc"
URL = "https://huggingface.co/datasets/moganai/TurkishOCR-Bench/resolve/" + REV + "/"
CATS = ("resmi_yeni", "resmi_eski", "taranmis", "tablo")


def select(rows, n=4):
    seen = set()
    for cat in CATS:
        group = sorted(
            (r for r in rows if r["kategori"] == cat),
            key=lambda r: hashlib.sha256(
                ("docbenchtr-v1:" + r["id"]).encode()
            ).digest(),
        )
        count = 0
        for r in group:
            if r["belge"] in seen:
                continue
            seen.add(r["belge"])
            yield r
            count += 1
            if count == n:
                break
        if count != n:
            raise ValueError(cat)


def plain(s):
    s = re.sub(r"</?[a-zA-Z][^>]*>", " ", s)
    s = re.sub(r"(?m)^#+\s*", "", s)
    return " ".join(unicodedata.normalize("NFC", unescape(s)).split())


def numeric_counts(reference, hypothesis):
    def numbers(s):
        return Counter(re.findall(r"\d+(?:[.,]\d+)*", s))

    gold = numbers(reference)
    return sum((gold & numbers(hypothesis)).values()), sum(gold.values())


def fetch(name):
    path = OUT / name
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError(name)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(
            URL + urllib.parse.quote(name), timeout=30
        ) as response:
            data = response.read()
        path.write_bytes(data)
    return path.read_bytes()


def main():
    import fitz
    from rapidfuzz.distance.Levenshtein import distance

    rows = list(map(json.loads, fetch("metadata.jsonl").splitlines()))
    if len(rows) != 488:
        raise ValueError("Unexpected reference set")
    results = []
    for r in select(rows):
        data = fetch(r["file_name"])
        img = fitz.Pixmap(data)
        if img.alpha:
            img = fitz.Pixmap(img, 0)
        if img.colorspace.n != 3:
            img = fitz.Pixmap(fitz.csRGB, img)
        img.set_dpi(144, 144)
        start = time.perf_counter()
        pdf = img.pdfocr_tobytes(language="tur", tessdata=str(ROOT / "models/tessdata"))
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            h = plain(doc[0].get_text())
        elapsed = time.perf_counter() - start
        ref = plain(r["dogru_metin"])
        matched, total = numeric_counts(ref, h)
        item = dict(
            matched_numbers=matched,
            reference_numbers=total,
            id=r["id"],
            category=r["kategori"],
            doc=r["belge"],
            sha256=hashlib.sha256(data).hexdigest(),
            seconds=elapsed,
            cer=distance(ref, h) / len(ref),
            wer=distance(ref.split(), h.split()) / len(ref.split()),
            empty=not bool(h),
        )
        results.append(item)
        print(r["id"], round(item["cer"], 3), flush=True)
    report = {
        "revision": REV,
        "engine": "Tesseract tur",
        "official_tob": False,
        "pages": results,
        "groups": {},
    }
    for key in CATS:
        subset = [r for r in results if r["category"] == key]
        report["groups"][key] = {
            k: mean(r[k] for r in subset) for k in ("cer", "wer", "seconds")
        }
        report["groups"][key].update(
            matched=sum(r["matched_numbers"] for r in subset),
            total=sum(r["reference_numbers"] for r in subset),
        )
    (OUT / "external.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["groups"])


if __name__ == "__main__":
    main()
