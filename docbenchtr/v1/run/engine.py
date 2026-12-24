"""Crash-safe, resumable JSONL run engine (DENETIM K6, Ö31)."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..protocol import PROTOCOL_VERSION


class DuplicateRecordError(ValueError):
    """Duplicate idempotency key in a run JSONL file."""


class HardwareInterruption(RuntimeError):
    """Raised to simulate/prevent a hardware interruption without terminal row."""


def compute_config_hash(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class RunConfig:
    run_id: str
    system_id: str
    split: str
    config: dict[str, Any]
    protocol_version: str = PROTOCOL_VERSION
    config_hash: str = field(init=False)

    def __post_init__(self) -> None:
        base = {
            "run_id": self.run_id,
            "system_id": self.system_id,
            "split": self.split,
            "protocol_version": self.protocol_version,
            **self.config,
        }
        self.config_hash = compute_config_hash(base)

    def identity(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "system_id": self.system_id,
            "split": self.split,
            "config_hash": self.config_hash,
            "protocol_version": self.protocol_version,
            "config": dict(self.config),
        }

    def with_changes(self, **changes: Any) -> "RunConfig":
        new_config = dict(self.config)
        new_config.update(changes)
        return RunConfig(
            run_id=self.run_id,
            system_id=self.system_id,
            split=self.split,
            config=new_config,
            protocol_version=self.protocol_version,
        )


@dataclass(frozen=True)
class Job:
    idempotency_key: str
    system_id: str
    question_id: str
    repeat_id: str
    payload: dict[str, Any] = field(default_factory=dict)


def job_key(system_id: str, question_id: str, repeat_id: str, config_hash: str) -> str:
    return hashlib.sha256(
        f"{system_id}|{question_id}|{repeat_id}|{config_hash}".encode("utf-8")
    ).hexdigest()


def read_jsonl_resilient(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read JSONL; truncate a partial trailing line and detect duplicate IDs.

    A non-terminal trailing line without newline or invalid JSON is moved to a
    quarantine file and excluded from completed jobs.  Invalid lines before the
    last line raise because they indicate corruption rather than interruption.
    """
    file_path = Path(path)
    if not file_path.exists():
        return [], {"truncated_recovered": 0, "quarantine_path": None}
    raw = file_path.read_bytes()
    lines = raw.split(b"\n")
    trailing_partial = len(lines) > 0 and lines[-1] != b""
    content_lines = lines[:-1] if trailing_partial else lines
    records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    valid_line_count = 0
    quarantine_lines: list[bytes] = []
    for index, line in enumerate(content_lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except Exception as error:
            if index == len(content_lines) - 1:
                quarantine_lines.append(line)
                trailing_partial = True
                continue
            raise ValueError(f"Corrupted JSONL line {index + 1} in {file_path}: {error}") from error
        key = record.get("idempotency_key")
        if not key:
            raise ValueError(f"JSONL line {index + 1} missing idempotency_key")
        if key in seen_keys:
            raise DuplicateRecordError(f"Duplicate idempotency_key {key} in {file_path}")
        seen_keys.add(key)
        records.append(record)
        valid_line_count += 1
    if trailing_partial:
        quarantine_path = file_path.with_suffix(file_path.suffix + ".quarantine")
        quarantine_path.parent.mkdir(parents=True, exist_ok=True)
        with quarantine_path.open("ab") as q:
            if trailing_partial and lines[-1] != b"":
                quarantine_lines.append(lines[-1])
            for line in quarantine_lines:
                q.write(line + b"\n")
        # Rewrite clean file atomically without the partial trailing line.
        clean = b"".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n"
            for record in records
        )
        temporary = file_path.with_suffix(file_path.suffix + ".tmp")
        temporary.write_bytes(clean)
        os.replace(temporary, file_path)
    else:
        quarantine_path = None
    return records, {
        "truncated_recovered": 1 if trailing_partial else 0,
        "quarantine_path": str(quarantine_path) if quarantine_path else None,
        "valid_records": valid_line_count,
    }


class RunStore:
    """Append-only JSONL store with recovery and duplicate protection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records: list[dict[str, Any]] = []
        self.by_key: dict[str, dict[str, Any]] = {}
        self.recovery: dict[str, Any] = {}
        self._handle = None
        self.load()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def load(self) -> None:
        self.records, self.recovery = read_jsonl_resilient(self.path)
        self.by_key = {r["idempotency_key"]: r for r in self.records}

    def completed_keys(self) -> set[str]:
        return {
            r["idempotency_key"] for r in self.records
            if r.get("status") in ("completed", "budget_exhausted", "failed")
        }

    def append(self, record: dict[str, Any]) -> None:
        key = record.get("idempotency_key")
        if not key:
            raise ValueError("record requires idempotency_key")
        if key in self.by_key:
            raise DuplicateRecordError(f"Duplicate idempotency_key {key}")
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8", newline="\n")
        self._handle.write(line)
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self.records.append(record)
        self.by_key[key] = record


def resume_run(
    store: RunStore,
    jobs: Sequence[Job],
    execute_fn: Callable[[Job], dict[str, Any]],
    *,
    on_error: str = "record_failed",
) -> dict[str, Any]:
    """Execute missing jobs exactly once; interrupted jobs keep the same identity.

    ``HardwareInterruption`` propagates without writing a terminal row so the
    next resume picks up the same idempotency key.  Other exceptions are
    recorded as failed rows (score zero, not hidden) unless ``on_error`` says
    ``raise``.
    """
    expected_keys = {job.idempotency_key for job in jobs}
    if len(expected_keys) != len(jobs):
        raise DuplicateRecordError("Job list contains duplicate idempotency keys")
    done_keys = store.completed_keys()
    executed = 0
    skipped = 0
    for job in jobs:
        if job.idempotency_key in done_keys:
            skipped += 1
            continue
        try:
            result = execute_fn(job)
        except HardwareInterruption:
            raise
        except Exception as error:
            if on_error == "raise":
                raise
            result = {
                "status": "failed",
                "error_reason": f"{type(error).__name__}: {error}",
                "final_ranked_pages": [],
                "visited_pages": [],
                "cited_pages": [],
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "budget_exhausted": False,
            }
        record = {
            "idempotency_key": job.idempotency_key,
            "system_id": job.system_id,
            "question_id": job.question_id,
            "repeat_id": job.repeat_id,
            **result,
        }
        store.append(record)
        done_keys.add(job.idempotency_key)
        executed += 1
    summary = summarize_run(store.records, expected_keys)
    summary["executed_this_resume"] = executed
    summary["skipped_existing"] = skipped
    return summary


def summarize_run(
    records: Sequence[Mapping[str, Any]],
    expected_keys: set[str] | None = None,
) -> dict[str, Any]:
    keys = [str(r["idempotency_key"]) for r in records]
    expected = expected_keys if expected_keys is not None else set(keys)
    present = set(keys) & expected
    missing = sorted(expected - present)
    status_counts: dict[str, int] = {}
    for record in records:
        if record["idempotency_key"] not in expected:
            continue
        status = str(record.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
    return {
        "expected_jobs": len(expected),
        "recorded_jobs": len(records),
        "present_expected": len(present),
        "missing_jobs": len(missing),
        "missing_job_keys": missing,
        "status_counts": status_counts,
        "publication_ready": len(missing) == 0 and len(records) == len(expected),
    }
