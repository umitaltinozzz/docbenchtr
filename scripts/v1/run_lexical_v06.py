"""Unscored v0.6 lexical retrieval run on the current drafts."""

import hashlib
import json
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from docbenchtr.v1.systems.classical import BM25Index


def main(*, candidate=False):
    target = root / "data/v1/reports/lexical_v06_unscored"
    if candidate:
        target = target.with_name("lexical_v06_preaudit")
    target.mkdir(exist_ok=True)
    source = root / "data/processed/extraction-v1/visible/pdftotext_ocr_base"
    queries = root / "data/v1/drafts/production_750/questions.json"
    if candidate:
        folder = root / "data/v1/annotation_pilot/hakem_750_v06/sonuclar/aday_v06"
        queries = folder / "records.json"
        questions = []
        for mode in ("dev", "test"):
            ids = json.loads((folder / f"{mode}_ids.json").read_bytes())
            inputs = json.loads((folder / f"{mode}_queries.json").read_bytes())
            for k, item in zip(ids, inputs, strict=True):
                assert set(item) == {"query", "document_id"}
                questions.append(
                    dict(
                        question_id=k,
                        document_id=item["document_id"],
                        question=item["query"],
                    )
                )
        ref = json.loads(queries.read_bytes())
        assert {
            (q["question_id"], q["question"], q["document_id"]) for q in questions
        } == {(q["question_id"], q["question"], q["document_id"]) for q in ref}
    else:
        questions = json.loads(queries.read_bytes())
    corpus = {}
    hashes = {}
    for f in sorted(source.glob("*.json")):
        raw = f.read_bytes()
        hashes[f.name] = hashlib.sha256(raw).hexdigest()
        items = json.loads(raw)
        doc = items[0]["document_id"]
        assert doc not in corpus and all(p["document_id"] == doc for p in items)
        corpus[doc] = {int(p["page_number"]): p["text"] for p in items}
        assert set(corpus[doc]) == set(range(1, len(items) + 1))
    assert len(corpus) == 20 and set(corpus) == {q["document_id"] for q in questions}
    assert len(questions) == len({q["question_id"] for q in questions}) == 750
    md = dict(
        scored=False,
        final_test=False,
        documents=len(corpus),
        pages=sum(map(len, corpus.values())),
        inputs=hashes,
        query_sha256=hashlib.sha256(queries.read_bytes()).hexdigest(),
        runs=[],
    )
    for stem in [False, True]:
        start = time.perf_counter()
        idx = BM25Index(corpus, stem=stem)
        indexed = time.perf_counter()
        results = {}
        for q in questions:
            doc = q["document_id"]
            ranked = idx.rank(doc, q["question"])
            assert len(ranked) == len(corpus[doc]) and set(ranked) == set(corpus[doc])
            results[q["question_id"]] = ranked
        elapsed = time.perf_counter() - indexed
        name = "stemmed_bm25" if stem else "bm25"
        data = json.dumps(results).encode()
        (target / (name + ".json")).write_bytes(data)
        md["runs"].append(
            dict(
                system=name,
                queries=len(results),
                config=idx.config(),
                index_s=indexed - start,
                retrieval_s=elapsed,
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
        (target / "status.json").write_text(json.dumps(md, indent=2), encoding="utf8")
        print(name, md["pages"], len(results), elapsed, flush=True)


if __name__ == "__main__":
    main(candidate="--candidate" in sys.argv)
