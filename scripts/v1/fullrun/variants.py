"""Optional OCR, visual and vector-store backends. Never substitute another method."""

import os
import base64
import io
import numpy as np
from state import sha, read, Wait, put, PREVIOUS
from models import pin


def render(code, p):
    import fitz
    from PIL import Image

    with fitz.open("pdf/" + code + ".pdf") as pdf:
        pix = pdf[p - 1].get_pixmap(dpi=120, colorspace=fitz.csRGB, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        img.thumbnail((1400, 1400))
        return img


def text_view(j, v, code, pages, ocr_pages):
    if v == "tika":
        return {x["page_number"]: x["text"] for x in read("tika/" + code + ".json")}
    if v == "olmocr":
        out = dict(pages)
        for p in ocr_pages:
            out[p] = read("olm/" + code + ".json")[str(p)]
        return out
    if v == "docling":
        from docling.document_converter import DocumentConverter

        def convert():
            obj = DocumentConverter().convert("pdf/" + code + ".pdf").document
            if len(obj.pages) != len(pages):
                raise Wait("Docling page mismatch")
            return {str(p): obj.export_to_markdown(page_no=p) for p in pages}

        return {int(p): t for p, t in j.once("view/docling/" + code, convert).items()}
    if v == "tesseract":
        import pytesseract

        def ocr(p):
            return pytesseract.image_to_string(render(code, p), lang="tur+eng")
    elif v == "paddleocr":
        from paddleocr import PaddleOCR

        model = PaddleOCR(
            lang="tr",
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

        def ocr(p):
            result = list(model.predict(np.asarray(render(code, p))[:, :, ::-1].copy()))
            return "\n".join(t for r in result for t in r["rec_texts"])
    else:
        return pages
    out = dict(pages)
    for p in ocr_pages:
        out[p] = j.once(f"view/{v}/{code}/{p}", lambda: ocr(p))
    return out


def store_search(doc, v, q):
    try:
        return _store_search(doc, v, q)
    except Exception as exc:
        if v != "qdrant_hnsw":
            raise
        code = getattr(exc, "status_code", None)
        if not isinstance(code, int):
            raise
        reason = {
            400: "istek biçimi veya sunucu limiti",
            401: "kimlik doğrulama",
            403: "izin",
            404: "adres veya koleksiyon",
            413: "istek boyutu",
            429: "kota veya hız sınırı",
        }.get(code, "sunucu yanıtı")
        import traceback

        stage = "qdrant_connect"
        for frame in traceback.extract_tb(exc.__traceback__):
            if frame.name == "_store_search":
                for method in (
                    "create_collection",
                    "collection_exists",
                    "count",
                    "upload_collection",
                    "get_collection",
                    "query_points",
                ):
                    if method in (frame.line or ""):
                        stage = "qdrant_" + method
        raise Wait(f"Qdrant HTTP {code} · {stage} · {reason}") from None


def _store_search(doc, v, q):
    from retrieval import fuse

    matrix = doc.dense.stores[doc.doc]._normalized
    vec = doc.embed(["query: " + q])[0]
    name = "dbtr_" + sha(matrix.tobytes())[:24]
    count = min(len(matrix), 10000)
    if v.startswith("qdrant"):
        from qdrant_client import QdrantClient, models

        remote = os.getenv("QDRANT_URL") if v == "qdrant_hnsw" else None
        if v == "qdrant_hnsw" and not remote:
            raise Wait("QDRANT_URL required for HNSW")
        if "qdrant" not in doc.special:
            client = (
                QdrantClient(
                    url=remote, api_key=os.getenv("QDRANT_API_KEY"), timeout=90
                )
                if remote
                else QdrantClient(":memory:")
            )
            if not client.collection_exists(name):
                client.create_collection(
                    name,
                    vectors_config=models.VectorParams(
                        size=len(vec), distance=models.Distance.COSINE
                    ),
                    optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1),
                    hnsw_config=models.HnswConfigDiff(
                        full_scan_threshold=1, m=16, ef_construct=100
                    ),
                )
            if client.count(name, exact=True).count != len(matrix):
                client.upload_collection(
                    name,
                    vectors=matrix,
                    ids=list(range(len(matrix))),
                    wait=True,
                    batch_size=32,
                )
            doc.special["qdrant"] = client
        client = doc.special["qdrant"]
        if v == "qdrant_hnsw":
            import time

            for _ in range(15):
                if (client.get_collection(name).indexed_vectors_count or 0) > 0:
                    break
                time.sleep(2)
            else:
                raise Wait("Qdrant HNSW not indexed")
        hits = client.query_points(
            name,
            query=vec,
            limit=count,
            search_params=models.SearchParams(exact=v == "qdrant_exact", hnsw_ef=128),
        ).points
        scores = [(h.id, h.score) for h in hits]
    else:
        if not os.getenv("OPENSEARCH_URL"):
            raise Wait("OPENSEARCH_URL required")
        from opensearchpy import OpenSearch, helpers

        if "os" not in doc.special:
            from urllib.parse import urlsplit
            import socket

            addr = urlsplit(os.environ["OPENSEARCH_URL"])
            try:
                socket.getaddrinfo(addr.hostname, addr.port or 443)
            except socket.gaierror:
                raise Wait(
                    "OpenSearch DNS · özel ağ veya adres kontrolü gerekli"
                ) from None
            client = OpenSearch(
                [os.environ["OPENSEARCH_URL"]], verify_certs=True, timeout=90
            )
            if not client.indices.exists(index=name):
                client.indices.create(
                    index=name,
                    body={
                        "settings": {"index.knn": True},
                        "mappings": {
                            "properties": {
                                "vec": {
                                    "type": "knn_vector",
                                    "dimension": len(vec),
                                    "method": {
                                        "name": "hnsw",
                                        "space_type": "cosinesimil",
                                        "engine": "lucene",
                                    },
                                }
                            }
                        },
                    },
                )
            if client.count(index=name)["count"] != len(matrix):
                helpers.bulk(
                    client,
                    (
                        {"_index": name, "_id": i, "_source": {"vec": row.tolist()}}
                        for i, row in enumerate(matrix)
                    ),
                    refresh=True,
                )
            doc.special["os"] = client
        res = doc.special["os"].search(
            index=name,
            body={
                "size": count,
                "_source": False,
                "query": {"knn": {"vec": {"vector": vec, "k": count}}},
            },
        )
        scores = [(int(h["_id"]), h["_score"]) for h in res["hits"]["hits"]]
    best = {}
    for i, score in scores:
        p = doc.units[i].page_number
        best[p] = max(best.get(p, -float("inf")), score)
    return fuse(
        [doc.bm.index.rank(doc.doc, q), sorted(best, key=lambda p: (-best[p], p))],
        doc.k,
    )


def gemini(part):
    import requests
    import time

    for delay in (15, 30, 60, None):
        r = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent",
            headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
            json={"content": {"parts": [part]}},
            timeout=90,
        )
        if r.status_code == 200:
            break
        if delay is None or r.status_code not in (429, 500, 502, 503, 504):
            raise Wait("Gemini HTTP " + str(r.status_code))
        hint = r.headers.get("Retry-After", "")
        if r.status_code == 429:
            try:
                details = r.json().get("error", {}).get("details", [])
                for item in details:
                    for violation in item.get("violations", []):
                        if "perday" in violation.get("quotaId", "").lower():
                            raise Wait("Gemini HTTP 429 · günlük kota")
                    value = item.get("retryDelay", "")
                    if value.endswith("s") and value[:-1].isdigit():
                        delay = max(delay, int(value[:-1]) + 1)
            except (ValueError, AttributeError, TypeError):
                pass
        if hint.isdigit():
            delay = max(delay, int(hint))
        if delay > 120:
            raise Wait("Gemini HTTP " + str(r.status_code) + " · uzun bekleme")
        print("Gemini HTTP", r.status_code, "bekleme", delay, flush=True)
        time.sleep(delay)
    vec = np.array(r.json()["embedding"]["values"], dtype=np.float32)
    return vec / np.linalg.norm(vec)


def load_processor(path):
    from colpali_engine.models import ColQwen2Processor

    proc = ColQwen2Processor.from_pretrained(
        path, use_fast=False, local_files_only=True
    )
    if proc.image_token_id != proc.tokenizer.convert_tokens_to_ids(proc.image_token):
        raise Wait("ColQwen token mismatch")
    return proc


class Visual:
    def __init__(self, s, j):
        self.s = s
        self.j = j
        if s == "19":
            import torch
            from colpali_engine.models import ColQwen2

            name = "vidore/colqwen2-v1.0"
            rev = pin(j, name)
            import json
            import shutil
            import tempfile
            from pathlib import Path
            from huggingface_hub import snapshot_download

            base = "vidore/colqwen2-base"
            adapter = Path(tempfile.mkdtemp())
            src = snapshot_download(
                name,
                revision=rev,
                allow_patterns=[
                    "adapter_config.json",
                    "adapter_model.safetensors",
                    "adapter_model.bin",
                    "*.json",
                    "merges.txt",
                    "*.jinja",
                ],
            )
            shutil.copytree(src, adapter, dirs_exist_ok=True)
            config = adapter / "adapter_config.json"
            meta = read(config)
            if meta["base_model_name_or_path"] != base:
                raise Wait("Unexpected ColQwen base")
            meta["base_model_name_or_path"] = snapshot_download(
                base, revision=pin(j, base)
            )
            config.write_text(json.dumps(meta))
            self.model = ColQwen2.from_pretrained(
                str(adapter), torch_dtype=torch.bfloat16, device_map="cuda:0"
            ).eval()
            try:
                self.proc = load_processor(str(adapter))
            except (OSError, TypeError, ValueError):
                self.proc = load_processor(meta["base_model_name_or_path"])
        if s == "20" and not os.getenv("COLIVARA_API_KEY"):
            raise Wait("COLIVARA_API_KEY required")
        if s == "21" and not os.getenv("GEMINI_API_KEY"):
            raise Wait("GEMINI_API_KEY required")

    def document(self, code, pages):
        if self.s == "20":

            def search(req):
                import requests

                collection = "dbtr_" + code.lower()
                res = requests.post(
                    "https://api.colivara.com/v1/search/",
                    headers={
                        "Authorization": "Bearer " + os.environ["COLIVARA_API_KEY"]
                    },
                    json={
                        "collection_name": collection,
                        "query": req.query,
                        "top_k": 10,
                    },
                    timeout=90,
                )
                if res.status_code != 200:
                    raise Wait(
                        "ColiVara " + collection + " HTTP " + str(res.status_code)
                    )
                payload = res.json()
                hits = payload if isinstance(payload, list) else payload["results"]
                if not hits:
                    raise Wait(
                        "ColiVara boş sonuç · koleksiyon ve indeks kontrolü "
                        + collection
                    )
                return [int(h["page_number"]) for h in hits]

            return search
        import torch

        paths = []
        for start in range(1, len(pages) + 1, 8):
            path = self.j.root / "visual" / f"{self.s}-{code}-{start}.npy"
            paths.append(path)
            if (
                path.exists()
                and path.with_suffix(".sha").exists()
                and sha(path.read_bytes()) == path.with_suffix(".sha").read_text()
            ):
                continue
            if self.s == "21":
                source = self.j.root.parent / PREVIOUS[:16] / "visual" / path.name
                check = source.with_suffix(".sha")
                if source.is_file() and check.is_file():
                    content = source.read_bytes()
                    if sha(content) == check.read_text().strip():
                        put(path, content)
                        put(path.with_suffix(".sha"), sha(content).encode())
                        continue
            imgs = [
                render(code, p) for p in range(start, min(start + 8, len(pages) + 1))
            ]
            if self.s == "19":
                with torch.inference_mode():
                    arr = (
                        self.model(
                            **self.proc.process_images(imgs).to(self.model.device)
                        )
                        .half()
                        .cpu()
                        .numpy()
                    )
            else:
                arr = []
                for img in imgs:
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    arr.append(
                        gemini(
                            {
                                "inline_data": {
                                    "mime_type": "image/png",
                                    "data": base64.b64encode(buf.getvalue()).decode(),
                                }
                            }
                        )
                    )
            buf = io.BytesIO()
            np.save(buf, np.asarray(arr), allow_pickle=False)
            put(path, buf.getvalue())
            put(path.with_suffix(".sha"), sha(buf.getvalue()).encode())
        arrays = [np.load(p, allow_pickle=False) for p in paths]

        def search(req):
            scores = []
            if self.s == "19":
                with torch.inference_mode():
                    query = self.model(
                        **self.proc.process_queries([req.query]).to(self.model.device)
                    )
                    for arr in arrays:
                        passages = torch.tensor(
                            arr, device=query.device, dtype=query.dtype
                        )
                        scores.extend(
                            self.proc.score_multi_vector(query, passages)[0].tolist()
                        )
            else:
                vec = gemini({"text": "task: search result | query: " + req.query})
                scores = np.concatenate(arrays) @ vec
            return sorted(pages, key=lambda p: (-scores[p - 1], p))[:10]

        return search
