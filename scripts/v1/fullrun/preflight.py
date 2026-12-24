"""Run tiny live probes without committing benchmark rows."""

from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
import re
import traceback
from state import Wait


KEYS = {
    "20": "COLIVARA_API_KEY",
    "21": "GEMINI_API_KEY",
    "axis-qdrant_hnsw": "QDRANT_URL",
    "axis-opensearch": "OPENSEARCH_URL",
}


def log(path, status, label, detail=""):
    now = datetime.now(timezone(timedelta(hours=3))).strftime("%H:%M:%S")
    line = f"{now}  {status:<8} {label}  {detail}".rstrip()
    with open(path, "a", encoding="utf8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def diagnostic(exc):
    # Report locations and known categories only. Never copy network bodies, URLs or prompts.
    stack = traceback.extract_tb(exc.__traceback__)
    frames = " > ".join(f"{Path(t.filename).name}:{t.lineno}" for t in stack[-4:])
    msg = str(exc)
    code = getattr(exc, "status_code", None)
    match = re.search(r"\bHTTP (\d{3})\b", msg)
    category = (
        f"HTTP {match[1]}" if match else f"HTTP {code}" if type(code) is int else ""
    )
    for token in (
        "günlük kota",
        "uzun bekleme",
        "ColQwen token mismatch",
        "qdrant_create_collection",
        "qdrant_collection_exists",
        "qdrant_count",
        "qdrant_upload_collection",
        "qdrant_get_collection",
        "qdrant_query_points",
        "qdrant_connect",
        "DNS",
        "ColiVara boş sonuç",
        "context overflow",
        "Empty or truncated output",
        "judge format",
        "vLLM exited",
        "vLLM startup timeout",
        "HNSW not indexed",
        "out of memory",
        "NoneType",
        "model server connection",
        "invalid ranking",
        "budget_exhausted",
        "empty pages",
        "OCR page",
        "refusal",
        "answer format",
        "schema",
        "no usable sample",
        "timed out",
        *KEYS.values(),
        "QDRANT_API_KEY",
    ):
        if token.lower() in msg.lower():
            category += " " + token
            break
    if isinstance(exc, ModuleNotFoundError) and re.fullmatch(r"[\w.]+", exc.name or ""):
        category += " " + exc.name
    return f"{type(exc).__name__} {category}  {frames}".strip()


def sample(flow, s):
    code = (
        "F03_ALT_SAYISTAY"
        if s in ("axis-olmocr", "axis-tesseract", "axis-paddleocr")
        else "H03_ALT_MEVZUAT"
        if s == "20"
        else "H01"
    )
    group = [
        k
        for k in flow.ids["dev"]
        if flow.sources[flow.requests[k].document_id]["code"] == code
    ]
    if not group:
        raise Wait("no usable sample")
    k = next((k for k in group if flow.gold[k]["answerable"]), group[0])
    return k, flow.requests[k].document_id


def check_system(f, s):
    from variants import Visual

    if s in KEYS and not os.getenv(KEYS[s]):
        raise Wait(KEYS[s])
    k, doc = sample(f, s)
    if (
        s in ("axis-paddleocr", "axis-tesseract", "axis-olmocr")
        and not f.sources[doc]["ocr"]
    ):
        raise Wait("OCR page")
    visual = Visual(s, f.j) if s in {"19", "20", "21"} else None
    runner = f.runner(s, doc, visual)
    result = f.retrieve(s, k, runner)
    if result.get("status", "done") != "done":
        raise Wait(result.get("error", result["status"]))
    if result.get("budget_exhausted") and not result["pages"]:
        raise Wait("budget_exhausted")
    if not result["pages"]:
        stats = f.j.data.get(f"graph-pages/{s}/{doc}", {}).get("value", {})
        if not stats.get("bad") or len(stats["bad"]) >= stats["pages"]:
            raise Wait("empty pages")
    return f"{f.sources[doc]['code']} · {len(result['pages'])} sayfa"
