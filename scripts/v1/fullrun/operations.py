"""Shared run plan, infrastructure errors and private, redacted diagnostics."""

import errno
import json
import os
import re
import time
import traceback
from pathlib import Path
from urllib.parse import quote
from state import put, save

SERVICES = {
    "qdrant": ("axis-qdrant_hnsw", ("QDRANT_URL", "QDRANT_API_KEY")),
    "opensearch": ("axis-opensearch", ("OPENSEARCH_URL",)),
    "colivara": ("20", ("COLIVARA_API_KEY",)),
    "gemini": ("21", ("GEMINI_API_KEY",)),
}
REMOTE = {system: keys for system, keys in SERVICES.values()}
PROBES = {"19", "10", "13", "14", *REMOTE}
PLAN = [
    ("judge", ()),
    ("visual", ("19",)),
    ("qwen", ("18", "7", "13", "14")),
    ("ocr", ("axis-paddleocr",)),
    ("answers", ()),
    ("judge", ()),
    ("visual", ("20", "21")),
    ("axes", ("axis-qdrant_hnsw", "axis-opensearch")),
    ("answers", ()),
    ("judge", ()),
    ("qwen", ("10",)),
    ("answers", ()),
    ("judge", ()),
]


def enabled(names):
    return {s for key, (s, _) in SERVICES.items() if key in names}


def require_lock(j, *, legacy=False):
    cfg = j.data["lock/settings"]["value"]
    if (
        cfg.get("run") != j.run
        or cfg.get("answer_concurrency") != 1
        or (
            not legacy
            and (cfg.get("index_concurrency") != 1 or cfg.get("judge_concurrency") != 1)
        )
        or cfg.get("rrf_k") != 30
    ):
        raise RuntimeError("Ayar kilidi geçersiz")
    return cfg


def meter(session, allowed, now):
    elapsed = max(0, now - session["start"]) / 3600
    session.update(
        elapsed_hours=elapsed, charged_hours=min(allowed, elapsed), updated=now
    )
    if "rate" in session:
        session["estimated_units"] = elapsed * session["rate"]


def fatal(exc):
    return isinstance(exc, OSError) and exc.errno in {
        errno.ENOSPC,
        errno.EIO,
        errno.EROFS,
        errno.ENOTCONN,
        errno.EDQUOT,
        errno.ESTALE,
    }


def redact(text, environment=None):
    text = str(text)
    for key, value in (os.environ if environment is None else environment).items():
        if value and (
            re.search(r"(KEY|TOKEN|PASSWORD|SECRET|CREDENTIAL|_URL)$", key, re.I)
            or key in ("HF_TOKEN", "AUTHORIZATION")
        ):
            for pattern in {value, quote(value, safe=""), json.dumps(value)[1:-1]}:
                text = text.replace(pattern, "[MASK]")
    text = re.sub(r"https?://[^\s'\"<>]+", "[URL]", text)
    text = re.sub(r"(?i)(?:bearer|basic)\s+[^\s,'\"]+", "[MASK]", text)
    text = re.sub(
        r"""(?i)(?:[\w-]*(?:api[_-]?key|authorization|password|token|secret))['"]?\s*[:=]\s*['"]?[^'"\s,}]+""",
        "[MASK]",
        text,
    )
    return re.sub(
        r"(?:AIza[\w-]{20,}|hf_[\w-]{15,}|sk-[\w-]{12,}|eyJ[\w-]+\.[\w-]+\.[\w-]+)",
        "[MASK]",
        text,
    )


def private_error(label, exc, raw=None, root=None, log="vllm.log"):
    root = root or os.getenv("DBTR_ROOT")
    if not root:
        return
    tail = ""
    p = Path(log)
    if p.is_file():
        with p.open("rb") as f:
            f.seek(max(0, p.stat().st_size - 16384))
            tail = f.read().decode("utf8", errors="replace")
    trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    path = Path(root) / "OZEL-HATALAR" / f"{time.time_ns()}.txt"
    put(
        path,
        redact(
            f"{label}\n{trace}\n--- MODEL ---\n{raw or ''}\n--- vllm.log ---\n{tail}"
        ).encode(),
    )


def page_report(j):
    counts = {}
    for key, row in j.data.items():
        if not key.startswith("graph-pages/"):
            continue
        _, system, doc = key.split("/", 2)
        counts.setdefault(system, {})[doc] = row["value"]
    for path in j.root.glob("graph-blocked-*.json"):
        from state import read

        system, doc = path.stem.removeprefix("graph-blocked-").split("-", 1)
        counts.setdefault(system, {}).setdefault(doc, read(path))
    result = {}
    for system, docs in counts.items():
        total = sum(v["pages"] for v in docs.values())
        bad = sum(len(v["bad"]) for v in docs.values())
        result[system] = dict(
            pages=total, failed=bad, ratio=bad / max(1, total), documents=docs
        )
    save(j.root / "graph-pages.json", result)
    return result
