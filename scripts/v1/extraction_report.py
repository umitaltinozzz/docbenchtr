"""Generate page coverage tables and figure only from verified extraction files."""

import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/processed/extraction-v1"
OUT = ROOT / "report/out/extraction"


def load_verified(source, engine):
    folder = BASE / engine / "full"
    code = source["code"]
    meta = json.loads((folder / (code + ".meta.json")).read_bytes())
    payload = (folder / (code + ".json")).read_bytes()
    pages = json.loads(payload)
    if (
        meta["engine"] != engine
        or meta["source_sha256"] != source["sha256"]
        or hashlib.sha256(payload).hexdigest() != meta["sha256"]
        or len(pages) != source["pdf_page_count"]
        or any(
            p["document_id"] != source["document_id"] or p["page_number"] != n
            for n, p in enumerate(pages, 1)
        )
    ):
        raise ValueError(f"Corrupt page mapping for {engine} {code}")
    return pages


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for src in json.loads((ROOT / "data/v1/sources.json").read_bytes()):
        a = load_verified(src, "pdftotext_ocr_base")
        t = load_verified(src, "tika")
        rows.append(
            dict(
                code=src["code"],
                field=src["field"],
                pages=len(a),
                base_empty=sum(not x["text"] for x in a),
                tika_empty=sum(not x["text"] for x in t),
                ocr_attempts=sum(x["ocr_applied"] for x in a),
                ocr_text=sum(x["text_source"] == "ocr" for x in a),
                only_base=sum(bool(x["text"]) and not y["text"] for x, y in zip(a, t)),
                only_tika=sum(bool(y["text"]) and not x["text"] for x, y in zip(a, t)),
            )
        )
    totals = sum(
        (Counter({k: v for k, v in row.items() if isinstance(v, int)}) for row in rows),
        Counter(),
    )
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "coverage.json").write_text(
        json.dumps(
            dict(measure="nonempty_text_only", totals=totals, documents=rows), indent=2
        ),
        "utf8",
    )
    fig, ax = plt.subplots(figsize=(10, 7.8))
    labels = [x["code"] for x in rows]
    for col, color, label, offset in [
        ("base_empty", "#00776d", "pdftotext + Türkçe Tesseract", -0.17),
        ("tika_empty", "#43568d", "Apache Tika (OCR kapalı)", 0.17),
    ]:
        y = [i + offset for i in range(len(rows))]
        ax.barh(
            y,
            [100 * (r["pages"] - r[col]) / r["pages"] for r in rows],
            height=0.30,
            color=color,
            label=label,
        )
        for pos, r in zip(y, rows):
            ax.text(
                101,
                pos,
                f"{r['pages'] - r[col]}/{r['pages']}",
                fontsize=7,
                va="center",
                color=color,
            )
    ax.set_yticks(range(len(rows)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xticks([0, 25, 50, 75, 100], ["%0", "%25", "%50", "%75", "%100"])
    ax.set_xlim(0, 115)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce2e5")
    ax.set_title(
        "Metin elde edilen fiziksel sayfaların oranı", loc="left", fontsize=15, pad=38
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    fig.text(
        0.025,
        0.015,
        "Sayılar metinli sayfa / toplam sayfa biçimindedir. Boş olmayan metin, doğru okuma garantisi vermez.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(OUT / "coverage.png", dpi=155)
    fig.savefig(OUT / "coverage.pdf")
    print(dict(totals))


if __name__ == "__main__":
    main()
