"""Resumable capacity measurement harness for a vLLM OpenAI-compatible server.

This script performs NO calls unless executed on an approved GPU session.
It appends measured rows as JSONL and resumes from existing idempotency keys.
"""
from __future__ import annotations

import argparse
import http.client
import json
import hashlib
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from docbenchtr.v1.llm.budget import PromptCacheKey
from docbenchtr.v1.run.engine import RunStore


def dev_capacity_sample(questions, pages_by_doc, limit=50):
    """Pick answerable dev items reproducibly without using test or stale pages."""
    seen = set()
    selected = []
    skipped = {}
    for q in sorted(questions, key=lambda item: item["question_id"]):
        qid = q["question_id"]
        if qid in seen or q.get("split") not in (None, "dev"):
            raise ValueError(f"Duplicate or non-dev item: {qid}")
        seen.add(qid)
        text = pages_by_doc.get(q["document_id"])
        if not q.get("answerable", True):
            skipped[qid] = "unanswerable"
            continue
        if not text:
            skipped[qid] = "document_unavailable"
            continue
        required = []
        for group in q.get("evidence_groups") or []:
            choices = group.get("alternatives") or []
            if not choices or any(not alt or any(type(n) is not int or not 1 <= n <= len(text)
                                                 for n in alt) for alt in choices):
                raise ValueError(f"Invalid evidence: {qid}")
            required.extend(min(choices, key=lambda alt: len(set(alt)-set(required))))
        pages = list(dict.fromkeys(required))
        if not pages or len(pages) > 5 or any(not text[n-1].strip() for n in pages):
            skipped[qid] = "evidence_unavailable_or_too_long"
            continue
        for n, value in enumerate(text, 1):
            if len(pages) == 5:
                break
            if n not in pages and value.strip():
                pages.append(n)
        if len(pages) != 5:
            skipped[qid] = "insufficient_pages"
        elif len(selected) < limit:
            selected.append((q, pages))
        else:
            skipped[qid] = "sample_limit"
    return selected, skipped


class ChatClient:
    """Persistent HTTP/1.1 connection pool (one keep-alive connection per thread).

    Reuses TCP connections without changing request payloads or model settings.
    """

    def __init__(self, endpoint: str, *, timeout: int = 600) -> None:
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported endpoint scheme: {endpoint}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout
        self._local = threading.local()

    def _connection(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self.scheme == "https":
                conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout)
            else:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            self._local.conn = conn
        return conn

    def _reset(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._local.conn = None

    def chat(self, model: str, messages: list[dict[str, Any]], max_tokens: int, timeout: int | None = None, *, cache_salt: str | None = None) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "seed": 20261217,
        }
        if cache_salt:
            payload["cache_salt"] = cache_salt
        body = json.dumps(payload).encode("utf-8")
        path = self.base_path + "/v1/chat/completions"
        headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        timeout = timeout or self.timeout
        last_error: Exception | None = None
        for attempt in range(2):
            conn = self._connection()
            conn.timeout = timeout
            try:
                conn.request("POST", path, body=body, headers=headers)
                response = conn.getresponse()
                raw = response.read().decode("utf-8")
                if response.status != 200 and any(x in raw.lower() for x in ("out of memory", "outofmemory")):
                    raise MemoryError("GPU OOM")
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}: {raw[:300]}")
                if (response.getheader("Connection") or "").lower() == "close":
                    self._reset()
                return json.loads(raw)
            except (http.client.RemoteDisconnected, http.client.CannotSendRequest,
                    ConnectionResetError, BrokenPipeError) as error:
                last_error = error
                self._reset()
                continue
            except Exception:
                self._reset()
                raise
        raise last_error or RuntimeError("HTTP connection failed")


def call_chat(endpoint: str, model: str, messages: list[dict[str, Any]], max_tokens: int, timeout: int, *, cache_salt: str | None = None) -> dict[str, Any]:
    """Single-shot urllib call kept as the transparent reference transport."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": 20261217,
    }
    if cache_salt:
        payload["cache_salt"] = cache_salt
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def run_batch(
    *,
    endpoint: str,
    model: str,
    jobs: list[dict[str, Any]],
    concurrency: int,
    ledger_path: Path,
    timeout: int = 600,
    transport: str = "persistent",
    share_prefix: bool = True,
) -> dict[str, Any]:
    if transport not in ("persistent", "urllib") or concurrency < 1:
        raise ValueError("Invalid batch settings")
    # One fresh namespace per arm; never warm a later arm with earlier answers.
    salt = secrets.token_hex(32)
    unique: dict[str, dict[str, Any]] = {}
    for job in jobs:
        key = job["idempotency_key"]
        if unique.setdefault(key, job) != job:
            raise ValueError("Conflicting jobs for the same key")
    store = RunStore(ledger_path)
    completed = store.completed_keys()
    pending = [
        job for job in unique.values()
        if job["idempotency_key"] not in completed
    ]

    client = ChatClient(endpoint, timeout=timeout)

    def execute(job: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            scope = salt if share_prefix else secrets.token_hex(32)
            if transport == "urllib":
                data = call_chat(endpoint, model, job["messages"], job["max_tokens"], timeout, cache_salt=scope)
            elif transport == "persistent":
                data = client.chat(model, job["messages"], job["max_tokens"], timeout, cache_salt=scope)
            else:
                raise ValueError(f"Unknown transport: {transport}")
            usage = data.get("usage") or {}
            choice = (data.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content")) or ""
            elapsed = (time.perf_counter() - started) * 1000.0
            details = usage.get("prompt_tokens_details") or {}
            return {
                "status": "completed",
                "latency_ms": elapsed,
                "input_tokens": int(usage.get("prompt_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or 0),
                "cache_reported": details.get("cached_tokens") is not None or usage.get("cached_tokens") is not None,
                "cached_prompt_tokens": int(details.get("cached_tokens") or usage.get("cached_tokens") or 0),
                "answer_text": text,
                "finish_reason": choice.get("finish_reason"),
            }
        except Exception as error:
            detail = str(error).lower()
            if isinstance(error, urllib.error.HTTPError):
                detail += error.read(4096).decode("utf8", errors="replace").lower()
            return {
                "status": "failed",
                "oom": isinstance(error, MemoryError) or "out of memory" in detail or "outofmemory" in detail,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
                "error_reason": f"{type(error).__name__}",
            }

    with store, ThreadPoolExecutor(max_workers=concurrency) as pool:
        # Keep the GPU fed without queuing the entire experiment on a failing server.
        queue = iter(pending)
        active: dict[Any, dict[str, Any]] = {}
        errors = sum(store.by_key[k]["status"] == "failed" for k in completed if k in unique)
        reported = sum(k in unique for k in completed)
        oom_seen = any(store.by_key[k].get("oom") for k in completed if k in unique)
        while True:
            if oom_seen or (reported and errors / reported > 0.20):
                if oom_seen and not active:
                    raise MemoryError("GPU OOM: stopped dispatching requests")
                if not active:
                    raise RuntimeError("Failure rate exceeded 20%")
            else:
                while len(active) < concurrency:
                    upcoming = next(queue, None)
                    if upcoming is None:
                        break
                    active[pool.submit(execute, upcoming)] = upcoming
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                store.append({**active.pop(future), **result})
                oom_seen = oom_seen or result.get("oom", False)
                reported += 1
                errors += int(result["status"] == "failed")
    return {"pending_executed": len(pending), "total_jobs": len(jobs), "ledger": str(ledger_path)}


def build_jobs(
    questions: list[dict[str, Any]],
    model: str,
    max_tokens: int,
    *,
    namespace: str = "",
) -> list[dict[str, Any]]:
    keyer = PromptCacheKey(
        model=model,
        revision="measured-session",
        temperature=0.0,
        seed=20261217,
        extra={"namespace": namespace} if namespace else None,
    )
    jobs = []
    for question in questions:
        messages = question.get("messages") or [
            {"role": "user", "content": question.get("prompt") or question["question"]}
        ]
        key = keyer.build(messages, str(question["question_id"]), max_tokens)
        jobs.append({
            "idempotency_key": key,
            "question_id": question["question_id"],
            "messages": messages,
            "max_tokens": max_tokens,
            "namespace": namespace,
        })
    return jobs


def make_capacity_record(
    raw_rows: list[dict[str, Any]],
    *,
    run_id: str,
    timestamp_utc: str,
    gpu_name: str,
    gpu_memory_gb: float,
    model: str,
    model_revision: str,
    dtype: str,
    vllm_version: str,
    context_length: int,
    max_output_tokens: int,
    concurrency: int,
    workload_id: str,
    stage: str,
    cache_state: str,
    peak_gpu_memory_gb: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Aggregate raw harness rows into one validated capacity ledger record."""
    from docbenchtr.v1.run.capacity import validate_capacity_record

    completed = [r for r in raw_rows if r.get("status") == "completed"]
    failed = [r for r in raw_rows if r.get("status") != "completed"]
    invalid = [
        r for r in completed
        if r.get("finish_reason") == "length" or not str(r.get("answer_text", "")).strip()
    ]
    record = {
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "gpu_name": gpu_name,
        "gpu_memory_gb": float(gpu_memory_gb),
        "model": model,
        "model_revision": model_revision,
        "dtype": dtype,
        "vllm_version": vllm_version,
        "context_length": int(context_length),
        "max_output_tokens": int(max_output_tokens),
        "concurrency": int(concurrency),
        "workload_id": workload_id,
        "stage": stage,
        "question_count": len(raw_rows),
        "completed_count": len(completed),
        "failed_count": len(failed),
        "invalid_output_count": len(invalid),
        "input_tokens": sum(int(r.get("input_tokens") or 0) for r in completed),
        "output_tokens": sum(int(r.get("output_tokens") or 0) for r in completed),
        "cached_prompt_tokens": sum(int(r.get("cached_prompt_tokens") or 0) for r in completed),
        "elapsed_seconds": float(elapsed_seconds),
        "peak_gpu_memory_gb": float(peak_gpu_memory_gb),
        "latencies_ms": [float(r.get("latency_ms") or 0.0) for r in completed],
        "cache_state": cache_state,
        "measured": True,
    }
    errors = validate_capacity_record(record)
    if errors:
        raise ValueError(f"Invalid capacity record: {errors}")
    return record


def arm_id(settings: dict[str, Any], jobs: list[dict[str, Any]]) -> str:
    """Separate ledger files for different workloads, revisions and policies."""
    payload = [settings, [job["idempotency_key"] for job in jobs]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def comparison_sample(rows: list[dict[str, Any]], elapsed: float | None) -> dict[str, Any]:
    """Fingerprint all outputs without copying prompts or answers into the report."""
    outputs = {}
    for row in rows:
        qid = row["question_id"]
        if (qid in outputs or row["status"] != "completed" or row.get("finish_reason") != "stop"
                or not row.get("answer_text", "").strip() or row["input_tokens"] <= 0
                or row["output_tokens"] <= 0):
            return {"eligible": False, "reason": "invalid, failed or duplicate row"}
        outputs[qid] = [row["messages"], row["max_tokens"], row["answer_text"],
                        row["input_tokens"], row["output_tokens"]]
    digest = hashlib.sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest()
    return {
        "eligible": bool(rows and elapsed and elapsed > 0),
        "count": len(rows), "digest": digest, "seconds": elapsed,
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "cached_tokens": (sum(r["cached_prompt_tokens"] for r in rows)
                          if all(r.get("cache_reported") for r in rows) else None),
    }


def compare_samples(base: dict[str, Any], candidate: dict[str, Any], expected: int) -> dict[str, Any]:
    valid = (base["eligible"] and candidate["eligible"]
             and base["count"] == candidate["count"] == expected
             and base["digest"] == candidate["digest"])
    return {"equivalent": valid, "speedup": base["seconds"] / candidate["seconds"] if valid else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--namespace", default="")
    parser.add_argument("--transport", choices=("persistent", "urllib"), default="persistent")
    args = parser.parse_args()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    jobs = build_jobs(
        questions, args.model, args.max_tokens,
        namespace=args.namespace or f"concurrency={args.concurrency}",
    )
    print(json.dumps(run_batch(
        endpoint=args.endpoint, model=args.model, jobs=jobs,
        concurrency=args.concurrency, ledger_path=Path(args.ledger),
        transport=args.transport,
    )))


if __name__ == "__main__":
    main()
