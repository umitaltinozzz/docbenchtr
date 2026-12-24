"""Private experiment archive. Never publish the corpus, keys or answer data."""

from pathlib import Path
import zipfile
import json
import hashlib
import re
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "colab/v1/DocBenchTR-TAM.zip"
LOCK = ROOT / "data/v1/releases/v0.6"


def read(p):
    return json.loads(p.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def enc(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":")).encode()


def prepare():
    key = "ac662aab7c3fee86a2212037ae6d492f1047a7bb90683a8703b1294d60795686"
    assert sha((LOCK / "manifest.json").read_bytes()) == key
    manifest = read(LOCK / "manifest.json")
    assert manifest["frozen"]
    for n, h in manifest["sha256"].items():
        assert sha((LOCK / n).read_bytes()) == h
    src = read(ROOT / "data/v1/sources.json")
    ids = {s: read(LOCK / (s + "_ids.json")) for s in ["dev", "test"]}
    ids["stable"] = read(LOCK / "stability.json")["selected_ids"]
    assert [len(set(ids[s])) for s in ids] == [75, 675, 100] and not set(
        ids["dev"]
    ) & set(ids["test"])
    questions = {}
    for s in ["dev", "test"]:
        questions.update(zip(ids[s], read(LOCK / (s + "_queries.json")), strict=True))
    gold = {
        r["question_id"]: {
            k: r[k]
            for k in (
                "answerable",
                "reference_answer",
                "required_claims",
                "evidence_groups",
                "field",
                "question_type",
            )
        }
        for r in read(LOCK / "records.json")
    }
    assert set(gold) == set(questions) and all(
        set(q) == {"document_id", "query"} for q in questions.values()
    )
    files = {
        "inputs/ids.json": enc(ids),
        "inputs/requests.json": enc(questions),
        "inputs/evaluation.json": enc(gold),
        "inputs/frozen.sha": key.encode(),
    }
    pilots = {s["document_id"]: s["filename"] for s in read(ROOT / "data/sources.json")}
    ocr = ROOT / "report/out/remoteprobe"
    mapped = read(ocr / "map.json")
    corp = ROOT / "data/processed/extraction-v1"
    meta = {}
    chunk_hashes = {
        s["code"]: s["chunks_sha256"]
        for s in read(corp / "structural/manifest.json")["documents"]
    }
    for s in src:
        code = s["code"]
        doc = s["document_id"]
        path = (
            ROOT / "data/raw" / pilots[doc]
            if s.get("pilot_overlap")
            else ROOT / "data/v1/raw" / (code + ".pdf")
        )
        blob = path.read_bytes()
        assert sha(blob) == s["sha256"]
        files["pdf/" + code + ".pdf"] = blob
        files["chunks/" + code + ".json"] = (
            corp / "structural" / (code + ".json")
        ).read_bytes()
        assert sha(files["chunks/" + code + ".json"]) == chunk_hashes[code]
        pages = read(corp / "visible/pdftotext_ocr_base" / (code + ".json"))
        assert [r["page_number"] for r in pages] == list(
            range(1, s["pdf_page_count"] + 1)
        )
        files["inputs/" + code + ".json"] = enc(
            {r["page_number"]: r["text"] for r in pages}
        )
        tika = read(corp / "visible/tika" / (code + ".json"))
        files["tika/" + code + ".json"] = enc(
            [dict(page_number=r["page_number"], text=r["text"]) for r in tika]
        )
        alt = {}
        for i, row in enumerate(mapped):
            if row["code"] == code and row["ocr"]:
                assert row["source_sha256"] == s["sha256"]
                result = read(ocr / "results/olmocr" / f"{i}.json")
                assert result["index"] == i
                alt[row["page"]] = re.sub(
                    r"^---.*?---\s*", "", result["text"], count=1, flags=re.S
                )
        files["olm/" + code + ".json"] = enc(alt)
        meta[doc] = dict(code=code, ocr=sorted(alt), pdf_sha256=s["sha256"])
    files["inputs/sources.json"] = enc(meta)
    assert len(src) == 20
    return files


def build():
    files = prepare()
    for path in [
        ROOT / "docbenchtr/__init__.py",
        *sorted((ROOT / "docbenchtr/v1").rglob("*.py")),
    ]:
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for name in [
        "state.py",
        "engine.py",
        "models.py",
        "retrieval.py",
        "variants.py",
        "reporting.py",
        "human.html",
        "baslat.py",
        "KILAVUZ.md",
    ]:
        files[name] = (HERE / name).read_bytes()
    files["checksums.json"] = enc({n: sha(raw) for n, raw in sorted(files.items())})
    tmp = OUT.with_suffix(".pending")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for n, raw in sorted(files.items()):
            if n.endswith(".py"):
                compile(raw, n, "exec")
            z.writestr(n, raw)
    with zipfile.ZipFile(tmp) as z:
        assert not z.testzip()
    os.replace(tmp, OUT)
    print(OUT, OUT.stat().st_size, sha(OUT.read_bytes()), len(files))


if __name__ == "__main__":
    build()
