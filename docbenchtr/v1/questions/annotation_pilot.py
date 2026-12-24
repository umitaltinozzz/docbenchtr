"""Resumable, blind, multi-agent annotation calibration pilot infrastructure.

Implements KILAVUZ §3-6 and DENETIM K11 / Ö10 / Ö15 for the first 50 new
drafts across five fields:

* generator A draft is taken from drafts JSON (separate generator session),
* blind annotator B = Claude CLI in an isolated read-only per-item workspace,
* blind annotator C = Gemini via the official ``agy`` CLI in sandbox mode
  (subscription-auth only; no Gemini API key and no paid fallback),
* locked first-round records are compared only after both are locked,
* adjudication runs only for disagreements or flagged items, with hidden
  identities and recorded presentation order and preference,
* agreement is computed only on completed locked pairs with explicit
  denominators; ``human_audit`` stays ``None``.

All state and raw outputs are written below ``out_dir`` (JSON/JSONL).
Provider failures/timeouts/quota errors are recorded as failed/missing with
an error, never filled with a fabricated decision.  Live provider calls
require ``DOCBENCHTR_ANNOTATION_PILOT_APPROVED=YES``; tests use injected fake
providers or ``dry_run``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..llm.gemini import redact_secrets
from ..protocol import FIELD_IDS, FIELD_LABELS, GUIDE_VERSION, SUBSEEDS, TYPE_PRIORITY
from .agreement import agreement_report
from .annotation import (
    DECISIONS,
    REJECT_CODES,
    AnnotationLockedError,
    adjudicate,
    compare_blind,
    lock_annotation,
    new_blind_record,
)
from .providers import (
    ProviderResult,
    call_agy_workspace,
    call_claude,
    call_claude_workspace,
    call_codex,
)
from .compact_blind import FULL_VERSION, full_call, lean_prompt
from .blind_workspace import (
    build_isolated_workspace,
    cleanup_workspace,
    load_guide_text,
    render_workspace_prompt,
)
from .workflow import (
    ModelFamilyAssignment,
    RolePolicyError,
    adjudicator_preference_stats,
    assert_prompt_blind,
    build_adjudication_prompt,
    build_blind_annotation_prompt,
)

APPROVAL_ENV_VAR = "DOCBENCHTR_ANNOTATION_PILOT_APPROVED"
APPROVAL_ENV_VALUE = "YES"

SCHEMA_VERSION = 1
DEFAULT_TARGET_TOTAL = 50
DEFAULT_PER_FIELD_TARGET = 10
DEFAULT_ADJUDICATOR_PROVIDER = "codex"
DEFAULT_ADJUDICATOR_MODEL = "gpt-6.1-terra"
DEFAULT_MODEL_B = "sonnet"
DEFAULT_MODEL_C = "gemini-4-neon-high"
BLIND_PROMPT_VERSION = "blind-annotation-v2-file-workspace"
ADJUDICATION_PROMPT_VERSION = "adjudication-v1"
DRY_RUN_SEED = SUBSEEDS["sampling"]

STAGE_STATUSES = ("pending", "running", "completed", "failed", "missing")
COMPARE_STATUSES = ("pending", "running", "completed", "blocked")
ADJUDICATION_STATUSES = (
    "pending", "running", "completed", "failed", "missing", "blocked", "not_required",
)
ITEM_STATUSES = (
    "pending",
    "annotation_incomplete",
    "annotation_failed",
    "ready_for_compare",
    "compared_agreed",
    "adjudication_pending",
    "adjudication_incomplete",
    "adjudication_failed",
    "complete",
)

# Blind package schema: ONLY these keys may reach B/C.
BLIND_PACKAGE_KEYS = frozenset({"question", "document_id", "page_count", "tools"})
BLIND_TOOL_KEYS = frozenset({"description", "paths", "page_texts"})

# Builder / other-annotator fields that must never leak into blind context.
FORBIDDEN_BLIND_KEYS = frozenset({
    "evidence_groups", "required_claims", "reference_answer", "evidence_spans",
    "question_type", "difficulty", "difficulty_reason", "planned_terms",
    "source_pages", "adjudication", "builder_rationale", "recommended_decision",
    "negative_evidence_pages", "unanswerable_reason", "annotations",
    "generator_model", "generator_revision", "prompt_hash", "seed", "origin",
    "tags", "split", "answerable", "reject_code", "decision", "rationale",
    "search_trace", "locked", "human_audit", "filter_flags", "inspection_flags",
    "field", "question_id", "builder_proposal", "other_annotator",
    "adjudicator_model", "final_decision", "final_evidence_groups",
    "final_required_claims", "final_reference_answer", "preferred_side",
    "source_answer", "answer",
})

# Free-text / structured builder fields whose values are treated as secrets.
_BUILDER_SECRET_FIELDS = (
    "reference_answer", "difficulty_reason", "unanswerable_reason",
    "builder_rationale", "planned_terms", "source_pages", "required_claims",
    "evidence_spans", "evidence_groups", "negative_evidence_pages",
    "recommended_decision", "adjudication", "tags", "search_trace",
)
_OTHER_SECRET_FIELDS = (
    "reference_answer", "rationale", "required_claims", "evidence_spans",
    "planned_terms", "reject_code",
)

TOOLS_DESCRIPTION_DEFAULT = (
    "Belgenin tüm sayfalarında sözcüksel, yoğun ve yapısal arama; "
    "sayfa metni ve sayfa görüntüsü okuma araçları"
)


class PilotError(RuntimeError):
    """Base class for annotation pilot errors."""


class ApprovalRequiredError(PilotError):
    """Live provider execution attempted without explicit owner approval."""


class BlindnessError(PilotError):
    """Raised when a blind package/prompt leaks forbidden builder fields."""


class PilotStateError(PilotError):
    """Malformed or unexpected pilot state/input."""


class AdjudicationNotAllowedError(PilotError):
    """Adjudication requested for an item that is not eligible."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sanitize_value(value: Any) -> Any:
    """Recursively redact secrets from values written to disk or stdout."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, Mapping):
        return {redact_secrets(str(k)): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact_secrets(str(value))


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    safe = _sanitize_value(payload)
    tmp.write_text(json.dumps(safe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, entry: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = _sanitize_value(dict(entry))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(safe, ensure_ascii=False) + "\n")


def classify_provider_error(error: str | None) -> str:
    text = str(error or "").casefold()
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if (
        "quota" in text
        or "429" in text
        or "rate limit" in text
        or "rate_limit" in text
        or "session limit" in text
        or "hit your" in text
        or "resets" in text
        or "resource_exhausted" in text
        or "resource exhausted" in text
        or "too many requests" in text
    ):
        return "quota"
    if "interrupt" in text:
        return "interrupted"
    if "parse" in text or "json" in text or "empty_result" in text or "empty result" in text:
        return "parse_error" if ("json" in text or "parse" in text) else "empty_result"
    if "approval" in text:
        return "approval_required"
    return "provider_error"


def require_live_approval() -> None:
    """Refuse live/paid provider execution without the explicit owner flag."""
    if os.environ.get(APPROVAL_ENV_VAR) != APPROVAL_ENV_VALUE:
        raise ApprovalRequiredError(
            "Live model/API calls are disabled. Set "
            f"{APPROVAL_ENV_VAR}={APPROVAL_ENV_VALUE} after owner approval, "
            "or use --dry-run / a fake provider for tests."
        )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class PilotConfig:
    model_b: str = DEFAULT_MODEL_B
    model_c: str = DEFAULT_MODEL_C
    adjudicator_provider: str = DEFAULT_ADJUDICATOR_PROVIDER
    adjudicator_model: str = DEFAULT_ADJUDICATOR_MODEL
    adjudicator_family: str = "openai"
    generator_family: str = "openai"
    annotator_b_family: str = "anthropic"
    annotator_c_family: str = "google"
    answer_judge_family: str = "separate_tbd"
    guide_version: str = GUIDE_VERSION
    blind_prompt_version: str = BLIND_PROMPT_VERSION
    adjudication_prompt_version: str = ADJUDICATION_PROMPT_VERSION
    gemini_env_file: str | None = None
    seed: int = DRY_RUN_SEED
    target_total: int = DEFAULT_TARGET_TOTAL
    per_field_target: int = DEFAULT_PER_FIELD_TARGET
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_b": self.model_b,
            "model_c": self.model_c,
            "adjudicator_provider": self.adjudicator_provider,
            "adjudicator_model": self.adjudicator_model,
            "adjudicator_family": self.adjudicator_family,
            "generator_family": self.generator_family,
            "annotator_b_family": self.annotator_b_family,
            "annotator_c_family": self.annotator_c_family,
            "answer_judge_family": self.answer_judge_family,
            "guide_version": self.guide_version,
            "blind_prompt_version": self.blind_prompt_version,
            "adjudication_prompt_version": self.adjudication_prompt_version,
            "gemini_env_file": self.gemini_env_file,
            "seed": self.seed,
            "target_total": self.target_total,
            "per_field_target": self.per_field_target,
            "dry_run": self.dry_run,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PilotConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    def role_policy(self) -> ModelFamilyAssignment:
        return ModelFamilyAssignment(
            generator=self.generator_family,
            annotator_b=self.annotator_b_family,
            annotator_c=self.annotator_c_family,
            adjudicator=self.adjudicator_family,
            answer_judge=self.answer_judge_family,
        )

    def role_policy_report(self) -> dict[str, Any]:
        return self.role_policy().report()


# ---------------------------------------------------------------------------
# Blind package / prompt enforcement
# ---------------------------------------------------------------------------

def build_blind_package(
    *,
    question: str,
    document_id: str,
    page_count: int,
    page_texts: Mapping[int | str, str] | Sequence[str] | None = None,
    page_paths: Sequence[str] | None = None,
    tools_description: str | None = None,
) -> dict[str, Any]:
    """Build the ONLY context allowed for blind annotators B/C.

    Contains solely: question text, document_id, page count, and search /
    page-access tool description, document-scoped page paths and page texts.
    """
    if isinstance(page_texts, Mapping):
        normalized_pages = {
            str(int(k)): str(v)
            for k, v in sorted(page_texts.items(), key=lambda kv: int(kv[0]))
        }
    elif isinstance(page_texts, Sequence) and not isinstance(page_texts, (str, bytes)):
        normalized_pages = {str(i + 1): str(v) for i, v in enumerate(page_texts)}
    else:
        normalized_pages = {}
    count = int(page_count) if page_count is not None else len(normalized_pages)
    if count <= 0 and normalized_pages:
        count = len(normalized_pages)
    paths = list(page_paths) if page_paths is not None else [
        f"pages/{document_id}/page-{page}.png" for page in range(1, max(count, 0) + 1)
    ]
    package = {
        "question": str(question),
        "document_id": str(document_id),
        "page_count": count,
        "tools": {
            "description": str(tools_description or TOOLS_DESCRIPTION_DEFAULT),
            "paths": [str(p) for p in paths],
            "page_texts": normalized_pages,
        },
    }
    validate_blind_package(package)
    return package


def _validate_key_tree(value: Any, allowed: frozenset[str], where: str) -> None:
    if isinstance(value, Mapping):
        for key in value:
            if key in FORBIDDEN_BLIND_KEYS:
                raise BlindnessError(f"Forbidden builder key {key!r} leaked in blind package at {where}")
            if key not in allowed:
                raise BlindnessError(f"Unexpected blind package key {key!r} at {where}")
    elif not isinstance(value, (str, int, float, bool, type(None))):
        raise BlindnessError(f"Unsupported blind package value at {where}: {type(value).__name__}")


def validate_blind_package(package: Mapping[str, Any]) -> None:
    """Reject any package with extra/forbidden keys or malformed shape."""
    if not isinstance(package, Mapping):
        raise BlindnessError("Blind package must be a mapping")
    _validate_key_tree(package, BLIND_PACKAGE_KEYS, "root")
    missing = BLIND_PACKAGE_KEYS - set(package)
    if missing:
        raise BlindnessError(f"Blind package missing keys: {sorted(missing)}")
    if not isinstance(package.get("question"), str) or not package["question"].strip():
        raise BlindnessError("Blind package question must be a non-empty string")
    if not isinstance(package.get("document_id"), str) or not package["document_id"].strip():
        raise BlindnessError("Blind package document_id must be a non-empty string")
    if not isinstance(package.get("page_count"), int) or package["page_count"] < 0:
        raise BlindnessError("Blind package page_count must be a non-negative int")
    tools = package.get("tools")
    if not isinstance(tools, Mapping):
        raise BlindnessError("Blind package tools must be a mapping")
    _validate_key_tree(tools, BLIND_TOOL_KEYS, "tools")
    if set(tools) != BLIND_TOOL_KEYS:
        raise BlindnessError(f"Blind package tools keys must be exactly {sorted(BLIND_TOOL_KEYS)}")
    if not isinstance(tools.get("description"), str):
        raise BlindnessError("tools.description must be a string")
    if not isinstance(tools.get("paths"), list) or not all(isinstance(p, str) for p in tools["paths"]):
        raise BlindnessError("tools.paths must be a list of strings")
    texts = tools.get("page_texts")
    if not isinstance(texts, Mapping):
        raise BlindnessError("tools.page_texts must be a mapping")
    for key, value in texts.items():
        if not str(key).isdigit():
            raise BlindnessError(f"tools.page_texts key must be a physical page number: {key!r}")
        if not isinstance(value, str):
            raise BlindnessError("tools.page_texts values must be strings")


def _collect_secret_values(value: Any, *, min_length: int = 4) -> set[str]:
    secrets: set[str] = set()
    if isinstance(value, str):
        stripped = value.strip()
        if len(stripped) >= min_length:
            secrets.add(stripped)
    elif isinstance(value, Mapping):
        for item in value.values():
            secrets |= _collect_secret_values(item, min_length=min_length)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            secrets |= _collect_secret_values(item, min_length=min_length)
    return secrets


def _builder_forbidden_values(
    builder_record: Mapping[str, Any] | None,
    other_record: Mapping[str, Any] | None = None,
) -> set[str]:
    values: set[str] = set()
    if builder_record:
        for key in _BUILDER_SECRET_FIELDS:
            if key in builder_record:
                values |= _collect_secret_values(builder_record.get(key))
    if other_record:
        for key in _OTHER_SECRET_FIELDS:
            if key in other_record:
                values |= _collect_secret_values(other_record.get(key))
    values.discard("")
    return values


def _strip_blind_input_region(prompt: str) -> str:
    """Return prompt text that must not contain builder keys/values.

    Removes the JSON output schema template (which legitimately names output
    keys such as ``evidence_groups``) and the document page-text JSON block
    (legitimate full-document source content).  Any leaked text outside the
    schema/document block is retained and checked.
    """
    doc_marker = "Belge sayfa metinleri"
    cutoff = prompt.find(doc_marker)
    suffix = ""
    if cutoff != -1:
        base_before = prompt[:cutoff]
        remainder = prompt[cutoff:]
        json_start = remainder.find("{")
        if json_start != -1:
            try:
                _, end = json.JSONDecoder().raw_decode(remainder[json_start:])
                suffix = remainder[json_start + end:]
            except Exception:
                suffix = ""
        else:
            suffix = remainder
    else:
        base_before = prompt
    schema_markers = (
        "Çıktı yalnız JSON:",
        "## Karar, ret kodları ve çıktı kuralları",
        "Ek metadata etiketleri",
        "## Ek metadata etiketleri",
    )
    cut = len(base_before)
    for schema_marker in schema_markers:
        idx = base_before.find(schema_marker)
        if idx != -1:
            cut = min(cut, idx)
    base_before = base_before[:cut]
    return base_before + suffix


def validate_blind_prompt(
    prompt: str,
    *,
    package: Mapping[str, Any] | None = None,
    builder_record: Mapping[str, Any] | None = None,
    other_record: Mapping[str, Any] | None = None,
    forbidden_keys: Sequence[str] | None = None,
) -> None:
    """Raise BlindnessError if rendered prompt leaks forbidden builder data."""
    if package is not None:
        validate_blind_package(package)
    keys = set(forbidden_keys or FORBIDDEN_BLIND_KEYS)
    input_region = _strip_blind_input_region(prompt)
    lowered = input_region.casefold()
    for key in sorted(keys):
        if key.casefold() in lowered:
            raise BlindnessError(f"Blind prompt leaks forbidden key {key!r}")
    # Also scan document-access wrapper (paths etc.) before raw page text JSON.
    doc_marker = "Belge sayfa metinleri"
    cutoff = prompt.find(doc_marker)
    if cutoff != -1:
        remainder = prompt[cutoff:]
        json_start = remainder.find("{")
        if json_start != -1:
            header = remainder[:json_start]
            for key in sorted(keys):
                if key.casefold() in header.casefold():
                    raise BlindnessError(f"Blind prompt document header leaks key {key!r}")
    question = str((package or {}).get("question") or "")
    document_id = str((package or {}).get("document_id") or "")
    secrets = _builder_forbidden_values(builder_record, other_record)
    for secret in sorted(secrets):
        if secret == question or secret == document_id:
            continue
        if secret in question:
            continue
        # Match as a standalone token/phrase so schema terms such as
        # "paraphrase_level" do not falsely match a builder tag "paraphrase".
        pattern = r"(?<!\w)" + re.escape(secret.casefold()) + r"(?!\w)"
        if re.search(pattern, lowered, flags=re.UNICODE):
            raise BlindnessError("Blind prompt leaks forbidden builder/annotator value")
    # assert_prompt_blind from workflow for key forbidden tokens (non-template).
    schema_free = input_region
    if builder_record:
        tokens = [str(builder_record.get("reference_answer") or "")]
        assert_prompt_blind(schema_free, [t for t in tokens if len(t) >= 4])


def _document_text_region(prompt: str) -> str:
    marker = "Belge sayfa metinleri"
    cutoff = prompt.find(marker)
    return prompt[cutoff:] if cutoff != -1 else ""


def render_blind_prompt(package: Mapping[str, Any]) -> str:
    """Render the existing workflow blind prompt from a validated package."""
    validate_blind_package(package)
    tools = package["tools"]
    description = (
        f"{tools['description']}\n"
        f"Hedef belge kapsamı: document_id={package['document_id']} "
        f"(fiziksel sayfa sayısı: {package['page_count']}).\n"
        "Belge sayfa erişim yolları (yalnız bu belge): "
        + json.dumps(tools["paths"], ensure_ascii=False)
    )
    base = build_blind_annotation_prompt(
        question_text=package["question"],
        document_id=package["document_id"],
        page_count=package["page_count"],
        tools_description=description,
    )
    document_block = (
        "\nBelge sayfa metinleri (yalnız bu belgenin kapsamı; sayfa numaraları 1'den başlar):\n"
        + json.dumps(tools["page_texts"], ensure_ascii=False)
        + "\n"
    )
    prompt = base + document_block
    validate_blind_prompt(prompt, package=package)
    return prompt


def validate_adjudication_prompt(
    prompt: str,
    *,
    records: Sequence[Mapping[str, Any]] = (),
    config: PilotConfig | None = None,
) -> None:
    """Ensure adjudicator sees anonymized candidates only (K11)."""
    lowered = prompt.casefold()
    identity_tokens: set[str] = {
        "openai", "codex", "gemini", "google", "anthropic", "claude", "gpt-",
        "qwen", "annotator", "annotator_b", "annotator_c", "agy",
    }
    if config is not None:
        for token in (config.model_b, config.model_c, config.adjudicator_model):
            if token:
                identity_tokens.add(str(token).casefold())
        for token in (config.annotator_b_family, config.annotator_c_family, config.generator_family):
            if token:
                identity_tokens.add(str(token).casefold())
    for record in records:
        for key in ("model", "annotator", "provider", "prompt_hash"):
            if record.get(key):
                token = str(record.get(key)).casefold()
                if len(token) > 1:
                    identity_tokens.add(token)
    for key in ("\"annotator\"", "\"model\"", "\"provider\"", "\"prompt_hash\""):
        if key in lowered:
            raise BlindnessError(f"Adjudication prompt leaks identity key {key}")
    for token in sorted(identity_tokens):
        if len(token) <= 1:
            continue
        if token in lowered:
            raise BlindnessError(f"Adjudication prompt leaks annotator identity token {token!r}")


# ---------------------------------------------------------------------------
# Draft extraction / calibration batch sampling
# ---------------------------------------------------------------------------

_FIELD_ALIASES: dict[str, str] = {fid: fid for fid in FIELD_IDS}
for _fid, _label in FIELD_LABELS.items():
    _FIELD_ALIASES[_label.casefold()] = _fid
_FIELD_ALIASES.update({
    "hukuk ve mevzuat": "hukuk",
    "hukuk": "hukuk",
    "law": "hukuk",
    "sağlık ve tıp": "saglik",
    "saglik": "saglik",
    "health": "saglik",
    "finans ve ekonomi": "finans",
    "finans": "finans",
    "finance": "finans",
    "eğitim ve akademi": "egitim",
    "egitim": "egitim",
    "education": "egitim",
    "mühendislik ve teknoloji": "muhendislik",
    "muhendislik": "muhendislik",
    "engineering": "muhendislik",
})


def normalize_field_name(value: Any) -> str:
    if value is None:
        return "unknown"
    raw = str(value).strip()
    if not raw:
        return "unknown"
    return _FIELD_ALIASES.get(raw.casefold(), raw)


def extract_draft_entries(payload: Any) -> list[dict[str, Any]]:
    """Normalize drafts JSON formats into entries {record, meta, entry_index}.

    Accepts the result of ``drafts_from_model_output`` directly, the payload
    written by ``run_generator_pilot.py`` (nested ``drafts``), or a plain list
    of question records.  Rejected (schema/filter) entries, pilot regression
    records and malformed entries without question/document are skipped.
    """
    if isinstance(payload, list):
        raw = payload
    elif isinstance(payload, Mapping):
        drafts = payload.get("drafts", payload.get("draft_records", []))
        if isinstance(drafts, Mapping):
            drafts = drafts.get("drafts", [])
        raw = drafts if isinstance(drafts, list) else []
    else:
        raw = []
    entries: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            continue
        if "record" in item and isinstance(item.get("record"), Mapping):
            record = deepcopy(dict(item["record"]))
            meta = {k: deepcopy(v) for k, v in item.items() if k != "record"}
        elif "question_id" in item and ("question" in item or "original_question" in item):
            record = deepcopy(dict(item))
            meta = {}
        else:
            continue
        if meta.get("schema_valid") is False:
            continue
        status = meta.get("status")
        if status is not None and status != "pending_blind_annotation":
            continue
        if record.get("origin") == "pilot_regression":
            continue
        qid = str(record.get("question_id") or "").strip()
        doc = str(record.get("document_id") or "").strip()
        question = str(record.get("question") or record.get("original_question") or "").strip()
        if not qid or not doc or not question:
            continue
        entries.append({"entry_index": index, "record": record, "meta": meta})
    return entries


def _resolve_entry_field(
    entry: Mapping[str, Any],
    field_by_document: Mapping[str, Any] | None,
    documents_meta: Mapping[str, Any] | None,
) -> str:
    record = entry["record"]
    meta = entry.get("meta") or {}
    for candidate in (record.get("field"), meta.get("field")):
        if candidate:
            return normalize_field_name(candidate)
    doc = str(record.get("document_id"))
    for mapping in (field_by_document, documents_meta):
        if isinstance(mapping, Mapping) and doc in mapping:
            value = mapping[doc]
            if isinstance(value, Mapping):
                value = value.get("field")
            if value:
                return normalize_field_name(value)
    return "unknown"


def extract_entry_flags(entry: Mapping[str, Any]) -> list[str]:
    record = entry["record"]
    meta = entry.get("meta") or {}
    flags: set[str] = set()
    for container in (meta.get("filter_flags"), record.get("filter_flags")):
        if isinstance(container, Mapping):
            for name in container.get("inspection_flags") or []:
                flags.add(str(name))
    for container in (meta, record):
        for name in container.get("flags") or container.get("inspection_flags") or []:
            flags.add(str(name))
        if container.get("flagged") is True:
            flags.add("manual_flag")
    return sorted(f for f in flags if f)


def _hash_sort_key(seed: int, *parts: str) -> str:
    return hashlib.sha256((str(seed) + "|" + "|".join(parts)).encode("utf-8")).hexdigest()


def select_calibration_batch(
    drafts: Any,
    *,
    fields: Sequence[str] = FIELD_IDS,
    per_field: int = DEFAULT_PER_FIELD_TARGET,
    target_total: int = DEFAULT_TARGET_TOTAL,
    seed: int = DRY_RUN_SEED,
    field_by_document: Mapping[str, Any] | None = None,
    documents_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic calibration sampler: 50 new drafts across five fields.

    First takes up to ``per_field`` per field ordered by a seeded SHA-256 key.
    Remaining capacity up to ``target_total`` is redistributed across fields
    that still have unused candidates.  Shortfalls and field imbalances are
    recorded explicitly; missing items are never invented.
    """
    if drafts and isinstance(drafts, list) and drafts and isinstance(drafts[0], Mapping) \
            and {"record", "meta", "entry_index"} <= set(drafts[0]):
        entries = list(drafts)
    else:
        entries = extract_draft_entries(drafts)
    documents_from_payload = documents_meta
    if documents_from_payload is None and isinstance(drafts, Mapping):
        maybe = drafts.get("documents")
        if isinstance(maybe, Mapping):
            documents_from_payload = maybe
    # Stable order independent of input order, dedupe by question_id.
    seen: set[str] = set()
    unique_entries: list[dict[str, Any]] = []
    for entry in sorted(entries, key=lambda e: (str(e["record"].get("question_id", "")), e.get("entry_index", 0))):
        qid = str(entry["record"]["question_id"])
        if qid in seen:
            continue
        seen.add(qid)
        unique_entries.append(entry)

    target_fields = [normalize_field_name(f) for f in fields]
    buckets: dict[str, list[dict[str, Any]]] = {f: [] for f in target_fields}
    unassigned: list[str] = []
    for entry in unique_entries:
        field_name = _resolve_entry_field(entry, field_by_document, documents_from_payload)
        if field_name in buckets:
            buckets[field_name].append(entry)
        else:
            unassigned.append(str(entry["record"]["question_id"]))
    for field_name in target_fields:
        buckets[field_name].sort(
            key=lambda e: _hash_sort_key(
                seed, "calibration", field_name, str(e["record"]["question_id"])
            )
        )

    positions = {f: 0 for f in target_fields}
    selected_entries: list[tuple[dict[str, Any], str, int, bool]] = []
    selected_ids: set[str] = set()
    field_selected: dict[str, list[str]] = {f: [] for f in target_fields}
    field_redistributed: dict[str, int] = {f: 0 for f in target_fields}

    # Pass 1: per-field quota.
    for field_name in target_fields:
        take = min(per_field, len(buckets[field_name]))
        for entry in buckets[field_name][:take]:
            qid = str(entry["record"]["question_id"])
            selected_ids.add(qid)
            field_selected[field_name].append(qid)
            selected_entries.append((entry, field_name, len(selected_entries) + 1, False))
            positions[field_name] += 1

    # Pass 2: redistribute remaining capacity round-robin over leftovers.
    remaining = max(0, target_total - len(selected_entries))
    round_index = 0
    while remaining > 0:
        progressed = False
        for field_name in target_fields:
            if remaining <= 0:
                break
            bucket = buckets[field_name]
            if positions[field_name] < len(bucket):
                entry = bucket[positions[field_name]]
                positions[field_name] += 1
                qid = str(entry["record"]["question_id"])
                if qid in selected_ids:
                    continue
                selected_ids.add(qid)
                field_selected[field_name].append(qid)
                field_redistributed[field_name] += 1
                selected_entries.append((entry, field_name, len(selected_entries) + 1, True))
                remaining -= 1
                progressed = True
        round_index += 1
        if not progressed:
            break

    field_reports: list[dict[str, Any]] = []
    imbalance_fields: list[str] = []
    for field_name in target_fields:
        available = len(buckets[field_name])
        sampled = len(field_selected[field_name])
        deficit_vs_target = max(0, per_field - sampled)
        if sampled != per_field:
            imbalance_fields.append(field_name)
        field_reports.append({
            "field": field_name,
            "available": available,
            "target": per_field,
            "selected": sampled,
            "shortfall_vs_target": deficit_vs_target,
            "redistributed_in": field_redistributed[field_name],
            "selected_ids": list(field_selected[field_name]),
        })

    shortfall = max(0, target_total - len(selected_entries))
    selected_payload = []
    for entry, field_name, rank, redistributed in selected_entries:
        record = entry["record"]
        meta = entry.get("meta") or {}
        selected_payload.append({
            "rank": rank,
            "question_id": str(record["question_id"]),
            "document_id": str(record["document_id"]),
            "field": field_name,
            "redistributed": redistributed,
            "record": deepcopy(record),
            "meta": deepcopy(meta),
            "flags": extract_entry_flags(entry),
        })

    reasons: list[str] = []
    if shortfall > 0:
        reasons.append(f"insufficient_eligible_drafts: selected {len(selected_entries)} of {target_total}")
    if imbalance_fields:
        reasons.append(
            "field_target_not_met: " + ", ".join(
                f"{item['field']} {item['selected']}/{per_field}"
                for item in field_reports if item["field"] in imbalance_fields
            )
        )
    if unassigned:
        reasons.append(f"unassigned_field_pool_excluded: {len(unassigned)}")
    return {
        "seed": seed,
        "sampler": "sha256_hash_sort_v1",
        "target_total": target_total,
        "per_field_target": per_field,
        "fields": target_fields,
        "field_reports": field_reports,
        "eligible_pool": len(unique_entries),
        "unassigned_pool_count": len(unassigned),
        "unassigned_ids": unassigned,
        "selected_count": len(selected_entries),
        "shortfall": shortfall,
        "field_imbalance": imbalance_fields,
        "shortfall_reasons": reasons,
        "selected_ids": [item["question_id"] for item in selected_payload],
        "selected": selected_payload,
        "human_audit": None,
    }


# ---------------------------------------------------------------------------
# Page-data helpers
# ---------------------------------------------------------------------------

def normalize_document_pages(data: Any) -> dict[str, dict[str, Any]]:
    """Normalize page access data to {doc_id: {page_texts, page_paths, page_count}}.

    Accepted forms:
      * {doc: ["page1 text", ...]}
      * {doc: {"1": "text", ...}}
      * {doc: {"pages"|"page_texts": [...], "page_paths": [...], "page_count": n}}
      * {"documents": {doc: ...}} or raw payload with ``pages_by_document`` /
        ``page_texts_by_document`` / ``document_pages``.
    """
    source = data
    if isinstance(data, Mapping):
        for key in (
            "pages_by_document", "document_pages", "page_texts_by_document",
            "document_page_texts", "documents",
        ):
            if key in data and isinstance(data[key], Mapping):
                source = data[key]
                break
    normalized: dict[str, dict[str, Any]] = {}
    if not isinstance(source, Mapping):
        return normalized
    for doc_id, value in source.items():
        doc = str(doc_id)
        page_texts: dict[str, str] = {}
        page_paths: list[str] | None = None
        page_count: int | None = None
        if isinstance(value, Mapping):
            raw_pages = value.get("page_texts", value.get("pages"))
            if isinstance(raw_pages, Mapping):
                page_texts = {str(int(k)): str(v) for k, v in raw_pages.items()}
            elif isinstance(raw_pages, list):
                page_texts = {str(i + 1): str(v) for i, v in enumerate(raw_pages)}
            elif raw_pages is None:
                nested = {
                    k: v for k, v in value.items()
                    if str(k).isdigit() or (isinstance(k, str) and k.startswith("page_"))
                }
                if nested:
                    page_texts = {
                        str(int(str(k).replace("page_", ""))): str(v)
                        for k, v in nested.items()
                    }
            raw_paths = value.get("page_paths", value.get("page_images", value.get("paths")))
            if isinstance(raw_paths, Mapping):
                page_paths = [str(p) for _, p in sorted(raw_paths.items(), key=lambda kv: int(kv[0]))]
            elif isinstance(raw_paths, list):
                page_paths = [str(p) for p in raw_paths]
            if isinstance(value.get("page_count"), int):
                page_count = int(value["page_count"])
        elif isinstance(value, list):
            page_texts = {str(i + 1): str(v) for i, v in enumerate(value)}
        elif isinstance(value, Mapping):
            page_texts = {str(int(k)): str(v) for k, v in value.items()}
        if not page_texts and isinstance(value, Mapping):
            digits = {str(k): str(v) for k, v in value.items() if str(k).isdigit()}
            page_texts = digits
        count = page_count if page_count is not None else len(page_texts)
        normalized[doc] = {
            "page_texts": page_texts,
            "page_paths": page_paths,
            "page_count": count,
        }
    return normalized


def _page_info_for_document(
    pages_data: Mapping[str, dict[str, Any]],
    document_id: str,
    fallback_page_count: int | None = None,
) -> dict[str, Any]:
    entry = pages_data.get(document_id) if isinstance(pages_data, Mapping) else None
    texts: dict[str, str] = {}
    paths: list[str] | None = None
    count = fallback_page_count or 0
    if isinstance(entry, Mapping):
        texts = {str(k): str(v) for k, v in (entry.get("page_texts") or {}).items()}
        raw_paths = entry.get("page_paths")
        if isinstance(raw_paths, list):
            paths = [str(p) for p in raw_paths]
        if entry.get("page_count"):
            count = int(entry["page_count"])
    if not count and texts:
        count = len(texts)
    if paths is None:
        paths = [f"pages/{document_id}/page-{page}.png" for page in range(1, max(count, 0) + 1)]
    return {
        "page_texts": texts,
        "page_paths": paths,
        "page_count": max(int(count), len(texts)),
        "available": bool(texts),
    }


# ---------------------------------------------------------------------------
# Provider adapters (real calls require approval; fake/dry-run offline)
# ---------------------------------------------------------------------------

def _coerce_provider_result(
    raw: Any,
    *,
    role: str,
    provider: str,
    requested_model: str,
    elapsed: float,
) -> ProviderResult:
    if isinstance(raw, ProviderResult):
        result = deepcopy(raw)
        if not result.provider:
            result.provider = provider
        if not result.model:
            result.model = requested_model
        if result.latency_seconds is None:
            result.latency_seconds = elapsed
        if result.error is None and not result.text:
            result.error = "empty_result"
        return result
    if isinstance(raw, Mapping):
        return ProviderResult(
            provider=str(raw.get("provider") or provider),
            model=str(raw.get("model") or requested_model),
            text=str(raw.get("text") or ""),
            input_tokens=raw.get("input_tokens"),
            output_tokens=raw.get("output_tokens"),
            cost_usd=raw.get("cost_usd"),
            latency_seconds=raw.get("latency_seconds", elapsed),
            raw_usage=dict(raw.get("raw_usage") or {}),
            error=raw.get("error") if raw.get("error") is not None else (None if raw.get("text") else "empty_result"),
        )
    text = str(raw or "")
    return ProviderResult(
        provider=provider,
        model=requested_model,
        text=text,
        latency_seconds=elapsed,
        error=None if text else "empty_result",
    )


def _dry_run_provider_core(prompt: str, *, role: str, model: str) -> ProviderResult:
    """Deterministic offline fake provider used only for --dry-run/tests."""
    question = ""
    for line in prompt.splitlines():
        if line.strip().startswith("Soru:"):
            question = line.split("Soru:", 1)[1].strip()
            break
    if not question:
        question = prompt[:120]
    digest = int(hashlib.sha256(("dry|" + question).encode("utf-8")).hexdigest()[:8], 16)
    page = (digest % 3) + 1
    if role in ("B", "C"):
        # For every 5th question B says edit while C says accept -> disagreement.
        disagree = digest % 5 == 0
        if disagree:
            decision = "edit" if role == "B" else "accept"
        else:
            decision = "accept"
        payload = {
            "decision": decision,
            "question_type": "direct_fact",
            "answerable": True,
            "difficulty": 2,
            "evidence_groups": [{"id": "A", "alternatives": [[page]]}],
            "required_claims": [{"group_id": "A", "text": "Kuru çalıştırma iddiası"}],
            "reference_answer": "Kuru çalıştırma cevabı",
            "evidence_spans": [{
                "group_id": "A", "alternative_index": 0, "page": page,
                "quote": "Kuru çalıştırma alıntısı", "visual_region": None,
            }],
            "reject_code": None,
            "rationale": f"Kuru çalıştırma gerekçesi ({role})",
            "search_trace": [f"dry-run arama sayfa {page}"],
            "locked": False,
        }
        text = json.dumps(payload, ensure_ascii=False)
        return ProviderResult(
            provider="dry-run",
            model=f"dry-run-{model}",
            text=text,
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(text) // 4),
            cost_usd=0.0,
            latency_seconds=0.0,
            raw_usage={"dry_run": True},
        )
    # Adjudicator
    preferred = "Aday 1" if digest % 2 == 0 else "Aday 2"
    payload = {
        "decision": "edit" if digest % 5 == 0 else "accept",
        "rationale": "Kuru çalıştırma hakem gerekçesi",
        "preferred_side": preferred,
        "final_question_type": "direct_fact",
        "final_answerable": True,
        "final_evidence_groups": [{"id": "A", "alternatives": [[page]]}],
        "final_required_claims": [{"group_id": "A", "text": "Kuru çalıştırma iddiası"}],
        "final_reference_answer": "Kuru çalıştırma cevabı",
    }
    text = json.dumps(payload, ensure_ascii=False)
    return ProviderResult(
        provider="dry-run",
        model=f"dry-run-{model}",
        text=text,
        input_tokens=max(1, len(prompt) // 4),
        output_tokens=max(1, len(text) // 4),
        cost_usd=0.0,
        latency_seconds=0.0,
        raw_usage={"dry_run": True},
    )


def dry_run_provider(prompt: str, *, role: str, model: str) -> ProviderResult:
    return _dry_run_provider_core(prompt, role=role, model=model)


def _live_provider_call(
    role: str,
    prompt: str,
    config: PilotConfig,
    *,
    workspace_dir: str | Path | None = None,
) -> ProviderResult:
    require_live_approval()
    if role in ("B", "C") and config.blind_prompt_version == FULL_VERSION:
        if workspace_dir is None:
            raise PilotError("Lean mode requires a complete isolated workspace")
        return full_call(role, prompt, workspace_dir, config.model_b if role == "B" else config.model_c)
    if role == "B":
        if workspace_dir is None:
            raise PilotError("Claude annotator requires an isolated blind workspace")
        return call_claude_workspace(prompt, workspace_dir=workspace_dir, model=config.model_b)
    if role == "C":
        if workspace_dir is None:
            raise PilotError("agy annotator requires an isolated blind workspace")
        return call_agy_workspace(prompt, workspace_dir=workspace_dir, model=config.model_c)
    if role == "adjudicator":
        provider = str(config.adjudicator_provider).strip().lower()
        if provider == "codex":
            return call_codex(prompt, model=config.adjudicator_model)
        if provider == "agy":
            if workspace_dir is None:
                raise PilotError("agy adjudicator requires an isolated workspace")
            return call_agy_workspace(
                prompt, workspace_dir=workspace_dir, model=config.adjudicator_model
            )
        if provider == "claude":
            return call_claude(prompt, model=config.adjudicator_model)
        raise PilotError(f"Unknown adjudicator provider: {config.adjudicator_provider!r}")
    raise PilotError(f"Unknown annotator role: {role!r}")


def invoke_provider(
    role: str,
    prompt: str,
    *,
    config: PilotConfig,
    provider_fn: Callable[..., Any] | None = None,
    dry_run: bool | None = None,
    workspace_dir: str | Path | None = None,
) -> tuple[ProviderResult, dict[str, Any]]:
    """Invoke a fresh one-shot provider session; never passes prior context."""
    use_dry = config.dry_run if dry_run is None else dry_run
    if role == "B":
        requested_model, provider_name = config.model_b, "claude"
    elif role == "C":
        requested_model, provider_name = config.model_c, "agy"
    else:
        requested_model = config.adjudicator_model
        provider_name = str(config.adjudicator_provider).strip().lower()
    session_id = uuid.uuid4().hex
    started = datetime.now(timezone.utc)
    elapsed_start = __import__("time").perf_counter()
    if provider_fn is not None:
        raw = provider_fn(prompt, role=role, model=requested_model)
        result = _coerce_provider_result(
            raw, role=role, provider=provider_name, requested_model=requested_model,
            elapsed=__import__("time").perf_counter() - elapsed_start,
        )
    elif use_dry:
        result = _dry_run_provider_core(prompt, role=role, model=requested_model)
    else:
        result = _live_provider_call(role, prompt, config, workspace_dir=workspace_dir)
    finished = datetime.now(timezone.utc)
    if result.latency_seconds is None:
        result.latency_seconds = (finished - started).total_seconds()
    session = {
        "fresh": True,
        "session_id": session_id,
        "shared_context": False,
        "prior_attempts_in_context": 0,
        "isolation": "one_shot_prompt_only",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
    }
    return result, session


# ---------------------------------------------------------------------------
# Idempotency / stage helpers
# ---------------------------------------------------------------------------

def build_idempotency_key(
    *,
    role: str,
    question_id: str,
    prompt_hash: str,
    model: str,
    prompt_version: str,
    guide_version: str,
) -> str:
    payload = {
        "role": role,
        "question_id": question_id,
        "prompt_hash": prompt_hash,
        "model": model,
        "prompt_version": prompt_version,
        "guide_version": guide_version,
    }
    return _sha256_text(_canonical_json(payload))


def _new_annotation_stage() -> dict[str, Any]:
    return {
        "status": "pending",
        "locked": False,
        "record": None,
        "idempotency_key": None,
        "attempt": 0,
        "error": None,
        "error_type": None,
        "prompt_hash": None,
        "prompt_version": None,
        "prompt_visibility": None,
        "model": None,
        "model_revision": None,
        "requested_model": None,
        "provider": None,
        "latency_seconds": None,
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
        "raw_usage": None,
        "raw_stdout": None,
        "parsed": None,
        "session": None,
        "started_at_utc": None,
        "finished_at_utc": None,
        "locked_at": None,
        "dry_run": False,
    }


def _new_compare_stage() -> dict[str, Any]:
    return {
        "status": "pending",
        "compared_at_utc": None,
        "both_locked": False,
        "agreement": None,
        "disagreements": None,
        "requires_adjudication": False,
        "adjudication_reasons": [],
        "flagged": False,
        "flags": [],
        "builder_proposal_visible": False,
        "missing_roles": [],
    }


def _new_adjudication_stage() -> dict[str, Any]:
    return {
        "status": "pending",
        "locked": False,
        "record": None,
        "idempotency_key": None,
        "attempt": 0,
        "error": None,
        "error_type": None,
        "prompt_hash": None,
        "prompt_version": None,
        "prompt_visibility": None,
        "presentation_order": None,
        "preferred_label": None,
        "preferred_side": None,
        "adjudicator_provider": None,
        "adjudicator_model": None,
        "model_revision": None,
        "raw_stdout": None,
        "parsed": None,
        "latency_seconds": None,
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
        "raw_usage": None,
        "session": None,
        "started_at_utc": None,
        "finished_at_utc": None,
        "locked_at": None,
        "dry_run": False,
    }


def _status_counts(statuses: Sequence[str], universe: Sequence[str]) -> dict[str, int]:
    counts = {name: 0 for name in universe}
    for status in statuses:
        counts[str(status)] = counts.get(str(status), 0) + 1
    return counts


def refresh_item_status(item: dict[str, Any]) -> None:
    b = item["annotations"]["B"]["status"]
    c = item["annotations"]["C"]["status"]
    compare = item["compare"]
    adj = item["adjudication"]
    statuses = {
        "generation_a": item["generation_a"].get("status", "missing"),
        "annotation_b": b,
        "annotation_c": c,
        "compare": compare["status"],
        "adjudication": adj["status"],
    }
    item["statuses"] = statuses
    if "failed" in (b, c):
        overall = "annotation_failed"
    elif b in ("missing", "running") or c in ("missing", "running"):
        overall = "annotation_incomplete"
    elif b == "pending" or c == "pending":
        overall = "pending"
    elif b == "completed" and c == "completed":
        if compare["status"] != "completed":
            overall = "ready_for_compare"
        elif not compare.get("requires_adjudication"):
            overall = "compared_agreed"
        elif adj["status"] == "completed":
            overall = "complete"
        elif adj["status"] == "failed":
            overall = "adjudication_failed"
        elif adj["status"] in ("missing", "running"):
            overall = "adjudication_incomplete"
        else:
            overall = "adjudication_pending"
    else:
        overall = "pending"
    item["status"] = overall
    item["human_audit"] = None


def _attempt_error_result(
    *,
    role: str,
    config: PilotConfig,
    error: str,
    elapsed: float,
) -> ProviderResult:
    provider = "claude" if role == "B" else "agy" if role == "C" else config.adjudicator_provider
    model = config.model_b if role == "B" else config.model_c if role == "C" else config.adjudicator_model
    return ProviderResult(
        provider=str(provider),
        model=model,
        text="",
        latency_seconds=elapsed,
        error=redact_secrets(error)[:500],
    )


# ---------------------------------------------------------------------------
# Blind annotation of one item
# ---------------------------------------------------------------------------

def _parse_json_lenient(text: str) -> tuple[Any, str]:
    """Parse strict JSON first; accept fenced/embedded JSON with recorded mode."""
    stripped = (text or "").strip()
    if stripped and not stripped.startswith("```"):
        try:
            value = json.loads(stripped)
            if isinstance(value, dict):
                return value, "strict"
        except Exception:
            pass
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        try:
            value = json.loads("\n".join(lines).strip())
            if isinstance(value, dict):
                return value, "fenced_json"
        except Exception:
            pass
    decoder = json.JSONDecoder()
    start = stripped.find("{")
    while start != -1:
        try:
            value, _end = decoder.raw_decode(stripped[start:])
            if isinstance(value, dict):
                return value, "embedded_json"
        except Exception:
            pass
        start = stripped.find("{", start + 1)
    return None, "unparseable"


def _validate_blind_output(
    role: str, parsed: Any, *, question_id: str,
    guide_version: str = GUIDE_VERSION, page_count: int | None = None,
    question: str = "", page_texts: Mapping | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(parsed, Mapping):
        return None, "blind output is not a JSON object"
    decision = parsed.get("decision")
    if decision not in DECISIONS:
        return None, f"invalid or missing decision: {decision!r}"
    answerable = parsed.get("answerable")
    if not isinstance(answerable, bool):
        return None, "answerable must be boolean"
    question_type = parsed.get("question_type")
    if question_type is not None and question_type not in TYPE_PRIORITY:
        return None, f"invalid question_type: {question_type!r}"
    if decision != "reject" and question_type not in TYPE_PRIORITY:
        return None, "question_type is required"
    reject_code = parsed.get("reject_code")
    if decision == "reject" and reject_code not in REJECT_CODES:
        return None, "reject requires a valid primary reject_code"
    if reject_code is not None and reject_code not in REJECT_CODES:
        return None, f"invalid reject_code: {reject_code!r}"
    difficulty = parsed.get("difficulty")
    if difficulty is not None and difficulty not in (1, 2, 3):
        return None, "difficulty must be 1, 2, 3 or null"
    evidence_groups = parsed.get("evidence_groups", [])
    required_claims = parsed.get("required_claims", [])
    evidence_spans = parsed.get("evidence_spans", [])
    if not isinstance(evidence_groups, list):
        return None, "evidence_groups must be a list"
    if not isinstance(required_claims, list):
        return None, "required_claims must be a list"
    if not isinstance(evidence_spans, list):
        return None, "evidence_spans must be a list"
    reference_answer = parsed.get("reference_answer")
    if reference_answer is not None and not isinstance(reference_answer, str):
        return None, "reference_answer must be string or null"
    search_trace = parsed.get("search_trace", [])
    if not isinstance(search_trace, list):
        return None, "search_trace must be a list"
    rationale = parsed.get("rationale", "")
    if not isinstance(rationale, str):
        return None, "rationale must be a string"
    if not answerable:
        if evidence_groups or required_claims or evidence_spans:
            return None, "answerable=false requires empty evidence_groups, required_claims and evidence_spans"
        if reference_answer is not None:
            return None, "answerable=false requires reference_answer null"
    if guide_version in ("0.5", "0.6"):
        from .calibration import validate_annotation

        issue = validate_annotation(parsed, page_count)
        if not issue and guide_version == "0.6":
            from .type_rules import validate_type

            issue = validate_type(parsed, question, page_texts)
        if issue:
            return None, issue
    metadata_labels = parsed.get("metadata")
    if metadata_labels is not None:
        if not isinstance(metadata_labels, Mapping):
            return None, "metadata must be an object when present"
        for flag in ("has_proper_name", "has_date", "has_article_number", "requires_multi_step"):
            if flag in metadata_labels and not isinstance(metadata_labels.get(flag), bool):
                return None, f"metadata.{flag} must be boolean"
        if "paraphrase_level" in metadata_labels and metadata_labels["paraphrase_level"] not in (0, 1, 2, None):
            return None, "metadata.paraphrase_level must be 0, 1, 2 or null"
        if "reasoning_steps" in metadata_labels:
            steps = metadata_labels["reasoning_steps"]
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                return None, "metadata.reasoning_steps must be integer >= 1"
    try:
        record = new_blind_record(
            annotator=role,
            question_id=question_id,
            decision=decision,
            question_type=question_type,
            answerable=answerable,
            difficulty=difficulty,
            evidence_groups=evidence_groups,
            required_claims=required_claims,
            reference_answer=reference_answer,
            evidence_spans=evidence_spans,
            reject_code=reject_code,
            rationale=rationale,
            search_trace=[str(x) for x in search_trace],
        )
    except ValueError as error:
        return None, str(error)
    if metadata_labels is not None:
        record["metadata_labels"] = dict(metadata_labels)
    if guide_version == "0.6":
        record["type_basis"] = parsed["type_basis"]
    return record, None


def calibration_guide(version: str) -> str:
    guide = load_guide_text()
    supplement = {"0.3": "KOR-KURALLAR-03.md", "0.4": "KALIBRASYON-04.md", "0.5": "KALIBRASYON-05.md", "0.6": "KALIBRASYON-06.md"}.get(version)
    if supplement:
        guide += "\n" + (Path(__file__).resolve().parents[3] / "docs/annotation" / supplement).read_text(encoding="utf-8")
    return guide


def annotate_item(
    *,
    engine: "AnnotationPilot",
    role: str,
    item: dict[str, Any],
    pages_data: Mapping[str, dict[str, Any]],
    provider_fn: Callable[..., Any] | None = None,
    dry_run: bool | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run one fresh blind annotation call for B or C and persist it.

    Returns an outcome dict: skipped / completed / failed / missing.
    """
    if role not in ("B", "C"):
        raise PilotError(f"Blind annotator role must be B or C, got {role!r}")
    stage = item["annotations"][role]
    if stage.get("status") == "completed" and stage.get("locked"):
        # Locked first-round records are immutable, even with force.
        return {"outcome": "skipped_locked", "question_id": item["question_id"], "role": role}
    if stage.get("status") == "completed" and not force:
        return {"outcome": "skipped_completed", "question_id": item["question_id"], "role": role}

    config = engine.config
    use_dry = config.dry_run if dry_run is None else dry_run
    if provider_fn is None and not use_dry:
        require_live_approval()

    document_id = str(item["document_id"])
    info = _page_info_for_document(pages_data, document_id)
    fallback_count = int(item.get("page_count") or 0)
    page_count = info["page_count"] or fallback_count
    package = build_blind_package(
        question=item["question"],
        document_id=document_id,
        page_count=page_count,
        page_texts=info["page_texts"],
        page_paths=info["page_paths"],
    )
    use_workspace = provider_fn is None and not use_dry
    workspace_dir: Path | None = None
    workspace_manifest: dict[str, Any] | None = None
    guide_text = None
    if use_workspace:
        guide_text = calibration_guide(config.guide_version)
        workspace_dir = Path(tempfile.mkdtemp(prefix=f"docbenchtr_blind_{role.lower()}_"))
        workspace_manifest = build_isolated_workspace(
            package, workspace_dir, guide_text=guide_text, guide_version=config.guide_version
        )
        prompt = render_workspace_prompt(
            package, workspace_manifest, guide_text=guide_text, guide_version=config.guide_version
        )
    else:
        prompt = render_blind_prompt(package)
        if config.guide_version == "0.6":
            prompt = calibration_guide("0.6") + "\n" + prompt
    builder_record = item["generation_a"].get("draft_record") or {}
    if config.blind_prompt_version == FULL_VERSION:
        prompt = lean_prompt(prompt)
    other_role = "C" if role == "B" else "B"
    other_stage = item["annotations"][other_role]
    other_record = other_stage.get("record") if other_stage.get("status") == "completed" else None
    # Hard blindness gate before any provider is called.
    validate_blind_prompt(
        prompt,
        package=package,
        builder_record=builder_record,
        other_record=other_record,
    )
    assert_prompt_blind(prompt, [
        str(v) for v in (
            builder_record.get("reference_answer"),
            builder_record.get("unplanned_term"),
        ) if isinstance(v, str) and len(v) >= 4
    ])

    prompt_hash = _sha256_text(prompt)
    prompt_version = config.blind_prompt_version
    requested_model = config.model_b if role == "B" else config.model_c
    provider_name = "claude" if role == "B" else "agy"
    workspace_manifest_file = None
    if workspace_manifest is not None:
        manifest_dir = Path(engine.out_dir) / "workspace_manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / f"{item['question_id']}_{role}_{uuid.uuid4().hex[:8]}.json"
        _atomic_write_json(manifest_path, workspace_manifest)
        workspace_manifest_file = str(manifest_path.relative_to(Path(engine.out_dir)))
    idempotency_key = build_idempotency_key(
        role=role,
        question_id=item["question_id"],
        prompt_hash=prompt_hash,
        model=requested_model,
        prompt_version=prompt_version,
        guide_version=config.guide_version,
    )
    if stage.get("status") == "completed" and stage.get("locked") \
            and stage.get("idempotency_key") != idempotency_key:
        # Never overwrite a locked record even if configuration changes.
        return {"outcome": "skipped_locked", "question_id": item["question_id"], "role": role}

    attempt = int(stage.get("attempt") or 0) + 1
    started_at = utc_now_iso()
    with engine._state_lock:
        stage.update({
            "status": "running",
            "error": None,
            "error_type": None,
            "attempt": attempt,
            "idempotency_key": idempotency_key,
            "prompt_hash": prompt_hash,
            "prompt_version": prompt_version,
            "prompt_visibility": {
                "role": f"annotator_{role}",
                "visible_fields": [
                    "question", "document_id", "page_count",
                    "tools.description", "tools.paths", "tools.page_texts",
                ],
                "hidden_fields": sorted(FORBIDDEN_BLIND_KEYS),
                "package_keys": sorted(package.keys()),
                "builder_suggestion_visible": False,
                "other_annotator_visible": False,
                "adjudication_visible": False,
                "page_scope_document_id": document_id,
                "page_numbers": sorted(int(p) for p in package["tools"]["page_texts"]),
                "page_data_available": bool(info["available"]),
                "prompt_template": (
                    "blind_workspace.render_workspace_prompt" if use_workspace
                    else "workflow.build_blind_annotation_prompt"
                ),
                "independent_fresh_session": True,
                "workspace_isolated": use_workspace,
                "workspace_strategy": (
                    "fresh temp dir outside repo; only GOREV.md, SORU.json, blind_packet.json, "
                    "pages/page-NNNN.txt and pages_manifest.json; sandboxed file tools"
                    if use_workspace else None
                ),
                "workspace_page_count": workspace_manifest["page_count"] if workspace_manifest else None,
                "workspace_included_pages": len(workspace_manifest["included_pages"]) if workspace_manifest else None,
                "workspace_missing_pages": workspace_manifest["missing_pages"] if workspace_manifest else None,
                "workspace_last_page_file": workspace_manifest["last_page_file"] if workspace_manifest else None,
                "workspace_empty_pages": workspace_manifest["empty_pages"] if workspace_manifest else None,
                "workspace_manifest_file": workspace_manifest_file,
            },
            "requested_model": requested_model,
            "provider": provider_name,
            "started_at_utc": started_at,
            "finished_at_utc": None,
            "dry_run": bool(use_dry),
            "record": None,
            "locked": False,
            "parsed": None,
            "raw_stdout": None,
            "session": None,
        })
        engine.save()  # persist running state for interruption recovery

    started_perf = __import__("time").perf_counter()
    try:
        try:
            result, session = invoke_provider(
                role, prompt, config=config, provider_fn=provider_fn, dry_run=use_dry,
                workspace_dir=workspace_dir,
            )
        finally:
            if workspace_dir is not None and os.environ.get("DOCBENCHTR_KEEP_BLIND_WORKSPACE") != "YES":
                cleanup_workspace(workspace_dir)
    except KeyboardInterrupt:
        with engine._state_lock:
            stage.update({
                "status": "missing",
                "locked": False,
                "record": None,
                "error": "interrupted",
                "error_type": "interrupted",
                "finished_at_utc": utc_now_iso(),
                "latency_seconds": __import__("time").perf_counter() - started_perf,
            })
            engine._log_raw({
                "event": "annotation_attempt",
                "role": role,
                "question_id": item["question_id"],
                "attempt": attempt,
                "status": "missing",
                "error": "interrupted",
                "error_type": "interrupted",
                "idempotency_key": idempotency_key,
            })
            refresh_item_status(item)
            engine.save()
        raise
    except Exception as error:  # provider raised; record failure, do not fabricate
        message = redact_secrets(f"{type(error).__name__}: {error}")[:500]
        error_type = classify_provider_error(message)
        with engine._state_lock:
            stage.update({
                "status": "failed",
                "locked": False,
                "record": None,
                "error": message,
                "error_type": error_type,
                "finished_at_utc": utc_now_iso(),
                "latency_seconds": __import__("time").perf_counter() - started_perf,
                "dry_run": bool(use_dry),
            })
            engine._log_raw({
                "event": "annotation_attempt",
                "role": role,
                "question_id": item["question_id"],
                "attempt": attempt,
                "status": "failed",
                "error": message,
                "error_type": error_type,
                "idempotency_key": idempotency_key,
                "dry_run": bool(use_dry),
            })
            refresh_item_status(item)
            engine.save()
        return {
            "outcome": "failed", "question_id": item["question_id"], "role": role,
            "error_type": error_type,
        }

    elapsed = result.latency_seconds if result.latency_seconds is not None else (
        __import__("time").perf_counter() - started_perf
    )
    raw_text = redact_secrets(result.text or "")
    model_name = str(result.model or requested_model)
    model_revision = str(
        (result.raw_usage or {}).get("model_revision")
        or (result.raw_usage or {}).get("modelVersion")
        or model_name
    )
    if not result.ok:
        error_message = redact_secrets(result.error or "empty_result")[:500]
        error_type = classify_provider_error(error_message)
        status = "missing" if error_type == "interrupted" else "failed"
        with engine._state_lock:
            stage.update({
                "status": status,
                "locked": False,
                "record": None,
                "error": error_message,
                "error_type": error_type,
                "model": model_name,
                "model_revision": model_revision,
                "latency_seconds": elapsed,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": result.cost_usd,
                "raw_usage": _sanitize_value(result.raw_usage or {}),
                "raw_stdout": raw_text,
                "parsed": None,
                "session": session,
                "finished_at_utc": utc_now_iso(),
                "dry_run": bool(use_dry),
            })
            engine._log_raw({
                "event": "annotation_attempt",
                "role": role,
                "question_id": item["question_id"],
                "attempt": attempt,
                "status": status,
                "error": error_message,
                "error_type": error_type,
                "raw_stdout": raw_text,
                "parsed": None,
                "provider": result.provider,
                "model": model_name,
                "model_revision": model_revision,
                "latency_seconds": elapsed,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": result.cost_usd,
                "raw_usage": _sanitize_value(result.raw_usage or {}),
                "session_id": session["session_id"],
                "prompt_hash": prompt_hash,
                "idempotency_key": idempotency_key,
                "dry_run": bool(use_dry),
            })
            refresh_item_status(item)
            engine.save()
        return {
            "outcome": status, "question_id": item["question_id"], "role": role,
            "error_type": error_type,
        }

    parsed_raw, extraction_mode = _parse_json_lenient(result.text or "")
    parsed = _sanitize_value(parsed_raw)
    record, validation_error = _validate_blind_output(
        role, parsed, question_id=item["question_id"],
        guide_version=config.guide_version, page_count=page_count,
        question=item["question"], page_texts=package["tools"]["page_texts"],
    )
    if validation_error or record is None:
        error_message = redact_secrets(validation_error or "invalid_output")[:500]
        error_type = "parse_error" if parsed is None else "invalid_output"
        with engine._state_lock:
            stage.update({
                "status": "failed",
                "locked": False,
                "record": None,
                "error": error_message,
                "error_type": error_type,
                "model": model_name,
                "model_revision": model_revision,
                "latency_seconds": elapsed,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": result.cost_usd,
                "raw_usage": _sanitize_value(result.raw_usage or {}),
                "raw_stdout": raw_text,
                "parsed": _sanitize_value(parsed),
                "session": session,
                "finished_at_utc": utc_now_iso(),
                "dry_run": bool(use_dry),
            })
            engine._log_raw({
                "event": "annotation_attempt",
                "role": role,
                "question_id": item["question_id"],
                "attempt": attempt,
                "status": "failed",
                "error": error_message,
                "error_type": error_type,
                "raw_stdout": raw_text,
                "parsed": _sanitize_value(parsed),
                "provider": result.provider,
                "model": model_name,
                "model_revision": model_revision,
                "latency_seconds": elapsed,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": result.cost_usd,
                "raw_usage": _sanitize_value(result.raw_usage or {}),
                "session_id": session["session_id"],
                "prompt_hash": prompt_hash,
                "idempotency_key": idempotency_key,
                "dry_run": bool(use_dry),
            })
            refresh_item_status(item)
            engine.save()
        return {
            "outcome": "failed", "question_id": item["question_id"], "role": role,
            "error_type": error_type,
        }

    finished_at = utc_now_iso()
    # Attach provenance metadata before locking so locked record is immutable.
    record["prompt_hash"] = prompt_hash
    record["prompt_version"] = prompt_version
    record["model"] = model_name
    record["model_revision"] = model_revision
    record["provider"] = result.provider
    record["latency_seconds"] = elapsed
    record["prompt_visibility"] = deepcopy(stage["prompt_visibility"])
    record["session_id"] = session["session_id"]
    try:
        locked_record = lock_annotation(record, timestamp=finished_at)
    except AnnotationLockedError as error:
        with engine._state_lock:
            stage.update({
                "status": "failed",
                "locked": False,
                "record": None,
                "error": redact_secrets(str(error)),
                "error_type": "lock_error",
                "finished_at_utc": finished_at,
                "session": session,
            })
            refresh_item_status(item)
            engine.save()
        return {
            "outcome": "failed", "question_id": item["question_id"], "role": role,
            "error_type": "lock_error",
        }
    with engine._state_lock:
        stage.update({
            "status": "completed",
            "locked": True,
            "record": locked_record,
            "locked_at": locked_record.get("locked_at"),
            "error": None,
            "error_type": None,
            "model": model_name,
            "model_revision": model_revision,
            "requested_model": requested_model,
            "provider": result.provider,
            "latency_seconds": elapsed,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "raw_usage": _sanitize_value(result.raw_usage or {}),
            "raw_stdout": raw_text,
            "parsed": _sanitize_value(parsed),
            "session": session,
            "finished_at_utc": finished_at,
            "dry_run": bool(use_dry),
        })
        engine._log_raw({
            "event": "annotation_attempt",
            "role": role,
            "question_id": item["question_id"],
            "attempt": attempt,
            "status": "completed",
            "locked": True,
            "raw_stdout": raw_text,
            "parsed": _sanitize_value(parsed),
            "record": locked_record,
            "provider": result.provider,
            "model": model_name,
            "model_revision": model_revision,
            "latency_seconds": elapsed,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "raw_usage": _sanitize_value(result.raw_usage or {}),
            "session_id": session["session_id"],
            "prompt_hash": prompt_hash,
            "idempotency_key": idempotency_key,
            "dry_run": bool(use_dry),
        })
        refresh_item_status(item)
        engine.save()
    return {"outcome": "completed", "question_id": item["question_id"], "role": role}


# ---------------------------------------------------------------------------
# Compare and adjudication helpers
# ---------------------------------------------------------------------------

def compare_item(item: dict[str, Any], *, now: str | None = None) -> dict[str, Any]:
    """Compare B and C only if both first-round records are completed+locked."""
    b_stage = item["annotations"]["B"]
    c_stage = item["annotations"]["C"]
    missing_roles = [
        role for role, stage in (("B", b_stage), ("C", c_stage))
        if not (stage.get("status") == "completed" and stage.get("locked") and stage.get("record"))
    ]
    compare_stage = item["compare"]
    if missing_roles:
        compare_stage.update({
            "status": "blocked",
            "both_locked": False,
            "agreement": None,
            "disagreements": None,
            "requires_adjudication": False,
            "adjudication_reasons": [],
            "missing_roles": missing_roles,
            "flagged": bool(item.get("flags")),
            "flags": list(item.get("flags") or []),
            "builder_proposal_visible": False,
            "compared_at_utc": now or utc_now_iso(),
        })
        refresh_item_status(item)
        return compare_stage
    builder_record = item["generation_a"].get("draft_record") or {}
    builder_proposal = {
        "answerable": builder_record.get("answerable"),
        "question_type": builder_record.get("question_type"),
        "evidence_groups": builder_record.get("evidence_groups") or [],
        "required_claims": builder_record.get("required_claims") or [],
        "reference_answer": builder_record.get("reference_answer"),
    }
    result = compare_blind(b_stage["record"], c_stage["record"], builder_proposal=builder_proposal)
    flags = list(item.get("flags") or [])
    reasons: list[str] = []
    if not result["agreement"]:
        reasons.append("disagreement")
    if flags:
        reasons.append("flagged")
    compare_stage.update({
        "status": "completed",
        "both_locked": True,
        "agreement": bool(result["agreement"]),
        "disagreements": list(result.get("disagreements") or []),
        "builder_matches_B": result.get("builder_matches_B"),
        "builder_matches_C": result.get("builder_matches_C"),
        "builder_proposal_visible": True,
        "flagged": bool(flags),
        "flags": flags,
        "requires_adjudication": bool(reasons),
        "adjudication_reasons": reasons,
        "missing_roles": [],
        "compared_at_utc": now or utc_now_iso(),
    })
    adj_stage = item["adjudication"]
    if not reasons:
        if adj_stage.get("status") != "completed":
            adj_stage["status"] = "not_required"
            adj_stage["record"] = None
            adj_stage["locked"] = False
    else:
        if adj_stage.get("status") in ("not_required", "blocked"):
            adj_stage["status"] = "pending"
    refresh_item_status(item)
    return compare_stage


def _validate_adjudication_output(
    parsed: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(parsed, Mapping):
        return None, "adjudication output is not a JSON object"
    decision = parsed.get("decision")
    if decision not in DECISIONS:
        return None, f"invalid or missing decision: {decision!r}"
    rationale = parsed.get("rationale", "")
    if not isinstance(rationale, str):
        return None, "rationale must be a string"
    preferred_side = parsed.get("preferred_side")
    allowed_pref = {"Aday 1", "Aday 2", "yeni", "new", "Yeni", "YENİ", None}
    if preferred_side not in allowed_pref:
        return None, f"invalid preferred_side: {preferred_side!r}"
    final_question_type = parsed.get("final_question_type")
    if final_question_type is not None and final_question_type not in TYPE_PRIORITY:
        return None, f"invalid final_question_type: {final_question_type!r}"
    final_answerable = parsed.get("final_answerable")
    if final_answerable is not None and not isinstance(final_answerable, bool):
        return None, "final_answerable must be boolean or null"
    final_groups = parsed.get("final_evidence_groups")
    if final_groups is not None and not isinstance(final_groups, list):
        return None, "final_evidence_groups must be a list or null"
    final_claims = parsed.get("final_required_claims")
    if final_claims is not None and not isinstance(final_claims, list):
        return None, "final_required_claims must be a list or null"
    final_ref = parsed.get("final_reference_answer")
    if final_ref is not None and not isinstance(final_ref, str):
        return None, "final_reference_answer must be string or null"
    reject_code = parsed.get("reject_code")
    if reject_code is not None and reject_code not in REJECT_CODES:
        return None, f"invalid reject_code: {reject_code!r}"
    return {
        "decision": decision,
        "rationale": rationale,
        "preferred_side": preferred_side,
        "final_question_type": final_question_type,
        "final_answerable": final_answerable,
        "final_evidence_groups": final_groups,
        "final_required_claims": final_claims,
        "final_reference_answer": final_ref,
        "reject_code": reject_code,
    }, None


def adjudication_presentation_order(question_id: str, seed: int) -> list[str]:
    digest = int(_hash_sort_key(seed, "adjudication-order", question_id)[:8], 16)
    return ["B", "C"] if digest % 2 == 0 else ["C", "B"]


def adjudicate_item(
    *,
    engine: "AnnotationPilot",
    item: dict[str, Any],
    provider_fn: Callable[..., Any] | None = None,
    dry_run: bool | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Adjudicate one item only if both records are locked and item eligible."""
    config = engine.config
    b_stage = item["annotations"]["B"]
    c_stage = item["annotations"]["C"]
    if not (b_stage.get("status") == "completed" and b_stage.get("locked")
            and c_stage.get("status") == "completed" and c_stage.get("locked")):
        raise AnnotationLockedError(
            "Adjudication requires both B and C first-round records to be locked"
        )
    compare_stage = item["compare"]
    if compare_stage.get("status") != "completed":
        raise AdjudicationNotAllowedError("Compare must complete before adjudication")
    if not compare_stage.get("requires_adjudication"):
        raise AdjudicationNotAllowedError(
            "Adjudication is only allowed for disagreements or flagged items"
        )
    adj_stage = item["adjudication"]
    if adj_stage.get("status") == "completed" and adj_stage.get("locked"):
        return {"outcome": "skipped_locked", "question_id": item["question_id"]}
    if adj_stage.get("status") == "completed" and not force:
        return {"outcome": "skipped_completed", "question_id": item["question_id"]}

    use_dry = config.dry_run if dry_run is None else dry_run
    if provider_fn is None and not use_dry:
        require_live_approval()

    order = adjudication_presentation_order(item["question_id"], config.seed)
    by_role = {"B": b_stage["record"], "C": c_stage["record"]}
    candidate_records = {"Aday 1": by_role[order[0]], "Aday 2": by_role[order[1]]}
    prompt = build_adjudication_prompt(
        question_text=item["question"],
        record_b=candidate_records["Aday 1"],
        record_c=candidate_records["Aday 2"],
        document_id=item["document_id"],
        tools_description=TOOLS_DESCRIPTION_DEFAULT,
    )
    validate_adjudication_prompt(
        prompt,
        records=[b_stage["record"], c_stage["record"]],
        config=config,
    )
    prompt_hash = _sha256_text(prompt)
    prompt_version = config.adjudication_prompt_version
    requested_model = config.adjudicator_model
    provider_name = str(config.adjudicator_provider).strip().lower()
    idempotency_key = build_idempotency_key(
        role="adjudicator",
        question_id=item["question_id"],
        prompt_hash=prompt_hash,
        model=requested_model,
        prompt_version=prompt_version,
        guide_version=config.guide_version,
    )
    attempt = int(adj_stage.get("attempt") or 0) + 1
    started_at = utc_now_iso()
    adj_stage.update({
        "status": "running",
        "error": None,
        "error_type": None,
        "attempt": attempt,
        "idempotency_key": idempotency_key,
        "prompt_hash": prompt_hash,
        "prompt_version": prompt_version,
        "presentation_order": order,
        "candidate_mapping": {"Aday 1": order[0], "Aday 2": order[1]},
        "prompt_visibility": {
            "role": "adjudicator",
            "visible_fields": ["question", "document_id", "tools.description", "Aday 1", "Aday 2"],
            "hidden_fields": [
                "annotator_identity", "model_identity", "provider", "builder_proposal",
            ],
            "anonymized": True,
            "presentation_order_recorded": True,
            "identities_hidden": True,
            "independent_fresh_session": True,
        },
        "adjudicator_provider": provider_name,
        "adjudicator_model": requested_model,
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "dry_run": bool(use_dry),
        "record": None,
        "locked": False,
        "parsed": None,
        "raw_stdout": None,
        "session": None,
    })
    engine.save()

    started_perf = __import__("time").perf_counter()
    try:
        result, session = invoke_provider(
            "adjudicator", prompt, config=config, provider_fn=provider_fn, dry_run=use_dry
        )
    except KeyboardInterrupt:
        adj_stage.update({
            "status": "missing",
            "locked": False,
            "record": None,
            "error": "interrupted",
            "error_type": "interrupted",
            "finished_at_utc": utc_now_iso(),
            "latency_seconds": __import__("time").perf_counter() - started_perf,
        })
        engine._log_raw({
            "event": "adjudication_attempt",
            "role": "adjudicator",
            "question_id": item["question_id"],
            "attempt": attempt,
            "status": "missing",
            "error": "interrupted",
            "error_type": "interrupted",
            "idempotency_key": idempotency_key,
        })
        refresh_item_status(item)
        engine.save()
        raise
    except Exception as error:
        message = redact_secrets(f"{type(error).__name__}: {error}")[:500]
        error_type = classify_provider_error(message)
        adj_stage.update({
            "status": "failed",
            "locked": False,
            "record": None,
            "error": message,
            "error_type": error_type,
            "finished_at_utc": utc_now_iso(),
            "latency_seconds": __import__("time").perf_counter() - started_perf,
        })
        engine._log_raw({
            "event": "adjudication_attempt",
            "role": "adjudicator",
            "question_id": item["question_id"],
            "attempt": attempt,
            "status": "failed",
            "error": message,
            "error_type": error_type,
            "idempotency_key": idempotency_key,
            "dry_run": bool(use_dry),
        })
        refresh_item_status(item)
        engine.save()
        return {"outcome": "failed", "question_id": item["question_id"], "error_type": error_type}

    elapsed = result.latency_seconds if result.latency_seconds is not None else (
        __import__("time").perf_counter() - started_perf
    )
    raw_text = redact_secrets(result.text or "")
    model_name = str(result.model or requested_model)
    model_revision = str(
        (result.raw_usage or {}).get("model_revision")
        or (result.raw_usage or {}).get("modelVersion")
        or model_name
    )
    if not result.ok:
        error_message = redact_secrets(result.error or "empty_result")[:500]
        error_type = classify_provider_error(error_message)
        status = "missing" if error_type == "interrupted" else "failed"
        adj_stage.update({
            "status": status,
            "locked": False,
            "record": None,
            "error": error_message,
            "error_type": error_type,
            "adjudicator_model": model_name,
            "model_revision": model_revision,
            "latency_seconds": elapsed,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "raw_usage": _sanitize_value(result.raw_usage or {}),
            "raw_stdout": raw_text,
            "parsed": None,
            "session": session,
            "finished_at_utc": utc_now_iso(),
            "dry_run": bool(use_dry),
        })
        engine._log_raw({
            "event": "adjudication_attempt",
            "role": "adjudicator",
            "question_id": item["question_id"],
            "attempt": attempt,
            "status": status,
            "error": error_message,
            "error_type": error_type,
            "raw_stdout": raw_text,
            "parsed": None,
            "provider": result.provider,
            "model": model_name,
            "model_revision": model_revision,
            "latency_seconds": elapsed,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "raw_usage": _sanitize_value(result.raw_usage or {}),
            "session_id": session["session_id"],
            "prompt_hash": prompt_hash,
            "idempotency_key": idempotency_key,
            "dry_run": bool(use_dry),
        })
        refresh_item_status(item)
        engine.save()
        return {"outcome": status, "question_id": item["question_id"], "error_type": error_type}

    parsed_raw_adj, _adj_extraction_mode = _parse_json_lenient(result.text or "")
    parsed = _sanitize_value(parsed_raw_adj)
    validated, validation_error = _validate_adjudication_output(parsed)
    if validation_error or validated is None:
        error_message = redact_secrets(validation_error or "invalid_output")[:500]
        error_type = "parse_error" if parsed is None else "invalid_output"
        adj_stage.update({
            "status": "failed",
            "locked": False,
            "record": None,
            "error": error_message,
            "error_type": error_type,
            "adjudicator_model": model_name,
            "model_revision": model_revision,
            "latency_seconds": elapsed,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "raw_usage": _sanitize_value(result.raw_usage or {}),
            "raw_stdout": raw_text,
            "parsed": _sanitize_value(parsed),
            "session": session,
            "finished_at_utc": utc_now_iso(),
            "dry_run": bool(use_dry),
        })
        engine._log_raw({
            "event": "adjudication_attempt",
            "role": "adjudicator",
            "question_id": item["question_id"],
            "attempt": attempt,
            "status": "failed",
            "error": error_message,
            "error_type": error_type,
            "raw_stdout": raw_text,
            "parsed": _sanitize_value(parsed),
            "provider": result.provider,
            "model": model_name,
            "model_revision": model_revision,
            "latency_seconds": elapsed,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "raw_usage": _sanitize_value(result.raw_usage or {}),
            "session_id": session["session_id"],
            "prompt_hash": prompt_hash,
            "idempotency_key": idempotency_key,
            "dry_run": bool(use_dry),
        })
        refresh_item_status(item)
        engine.save()
        return {"outcome": "failed", "question_id": item["question_id"], "error_type": error_type}

    finished_at = utc_now_iso()
    preferred_raw = validated["preferred_side"]
    if preferred_raw in ("Aday 1", "Aday 2"):
        preferred_label = preferred_raw
        preferred_side = order[0] if preferred_raw == "Aday 1" else order[1]
    else:
        preferred_label = preferred_raw or "yeni"
        preferred_side = "yeni"

    adjudicator_model_name = f"{provider_name}:{model_name}"
    adjudication_record = adjudicate(
        b_stage["record"],
        c_stage["record"],
        adjudicator_model=adjudicator_model_name,
        decision=validated["decision"],
        rationale=validated["rationale"],
        final_evidence_groups=validated["final_evidence_groups"],
        final_question_type=validated["final_question_type"],
        final_answerable=validated["final_answerable"],
        presentation_order=order,
        timestamp=finished_at,
    )
    adjudication_record.update({
        "preferred_side": preferred_side,
        "preferred_label": preferred_label,
        "candidate_mapping": {"Aday 1": order[0], "Aday 2": order[1]},
        "reject_code": validated["reject_code"],
        "final_required_claims": validated["final_required_claims"],
        "final_reference_answer": validated["final_reference_answer"],
        "adjudicator_provider": provider_name,
        "adjudicator_family": config.adjudicator_family,
        "model": model_name,
        "model_revision": model_revision,
        "prompt_hash": prompt_hash,
        "prompt_version": prompt_version,
        "prompt_visibility": deepcopy(adj_stage["prompt_visibility"]),
        "idempotency_key": idempotency_key,
        "locked": True,
        "locked_at": finished_at,
        "session_id": session["session_id"],
    })
    adj_stage.update({
        "status": "completed",
        "locked": True,
        "record": adjudication_record,
        "locked_at": finished_at,
        "error": None,
        "error_type": None,
        "preferred_label": preferred_label,
        "preferred_side": preferred_side,
        "adjudicator_model": model_name,
        "model_revision": model_revision,
        "latency_seconds": elapsed,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "raw_usage": _sanitize_value(result.raw_usage or {}),
        "raw_stdout": raw_text,
        "parsed": _sanitize_value(parsed),
        "session": session,
        "finished_at_utc": finished_at,
        "dry_run": bool(use_dry),
    })
    engine._log_raw({
        "event": "adjudication_attempt",
        "role": "adjudicator",
        "question_id": item["question_id"],
        "attempt": attempt,
        "status": "completed",
        "locked": True,
        "raw_stdout": raw_text,
        "parsed": _sanitize_value(parsed),
        "record": adjudication_record,
        "provider": result.provider,
        "model": model_name,
        "model_revision": model_revision,
        "latency_seconds": elapsed,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "raw_usage": _sanitize_value(result.raw_usage or {}),
        "session_id": session["session_id"],
        "prompt_hash": prompt_hash,
        "idempotency_key": idempotency_key,
        "dry_run": bool(use_dry),
    })
    refresh_item_status(item)
    engine.save()
    return {
        "outcome": "completed", "question_id": item["question_id"],
        "preferred_side": preferred_side,
    }


# ---------------------------------------------------------------------------
# Agreement / report builders
# ---------------------------------------------------------------------------

def build_agreement_summary(state: Mapping[str, Any]) -> dict[str, Any]:
    """Agreement report over completed locked pairs only with denominators."""
    items = list((state.get("items") or {}).values())
    records: list[dict[str, Any]] = []
    excluded_b = 0
    excluded_c = 0
    excluded_both = 0
    for item in items:
        b_stage = item["annotations"]["B"]
        c_stage = item["annotations"]["C"]
        b_ok = b_stage.get("status") == "completed" and bool(b_stage.get("locked")) and bool(b_stage.get("record"))
        c_ok = c_stage.get("status") == "completed" and bool(c_stage.get("locked")) and bool(c_stage.get("record"))
        if not b_ok and not c_ok:
            excluded_both += 1
        elif not b_ok:
            excluded_b += 1
        elif not c_ok:
            excluded_c += 1
        # Top-level evidence_groups intentionally empty so agreement.py never
        # falls back to builder pages; only annotator evidence sets are used.
        records.append({
            "question_id": item["question_id"],
            "document_id": item["document_id"],
            "field": item.get("field"),
            "evidence_groups": [],
            "annotations": {
                "B": deepcopy(b_stage["record"]) if b_ok else {},
                "C": deepcopy(c_stage["record"]) if c_ok else {},
            },
            "human_audit": None,
        })
    report = agreement_report(records)
    report["denominator"] = {
        "selected_items": len(items),
        "paired_completed_locked": report.get("paired_records", 0),
        "excluded_missing_or_failed_B_only": excluded_b,
        "excluded_missing_or_failed_C_only": excluded_c,
        "excluded_both_not_completed": excluded_both,
        "rule": "kappa and agreement metrics use only pairs where both B and C first-round records are completed and locked; missing/failed items are excluded and never imputed",
        "type_kappa_n": report.get("type_kappa_n"),
        "note": "two empty page sets are excluded from page exact/Jaccard per guide §6.1",
    }
    report["human_audit"] = None
    return report


def build_pilot_report(state: Mapping[str, Any]) -> dict[str, Any]:
    items = list((state.get("items") or {}).values())
    b_statuses = [item["annotations"]["B"].get("status") for item in items]
    c_statuses = [item["annotations"]["C"].get("status") for item in items]
    compare_statuses = [item["compare"].get("status") for item in items]
    adj_statuses = [item["adjudication"].get("status") for item in items]
    gen_statuses = [item["generation_a"].get("status", "missing") for item in items]
    complete_pairs = sum(
        1 for item in items
        if item["annotations"]["B"].get("status") == "completed"
        and item["annotations"]["B"].get("locked")
        and item["annotations"]["C"].get("status") == "completed"
        and item["annotations"]["C"].get("locked")
    )
    disagreements = sum(
        1 for item in items
        if item["compare"].get("status") == "completed" and item["compare"].get("agreement") is False
    )
    flagged = sum(1 for item in items if item.get("flags"))
    adjudication_completed_records = [
        deepcopy(item["adjudication"]["record"])
        for item in items
        if item["adjudication"].get("status") == "completed" and item["adjudication"].get("record")
    ]
    adjudication_required = sum(
        1 for item in items
        if item["compare"].get("status") == "completed" and item["compare"].get("requires_adjudication")
    )
    preference = adjudicator_preference_stats(adjudication_completed_records)
    preference["adjudications_completed"] = len(adjudication_completed_records)
    preference["adjudication_required"] = adjudication_required
    preference["denominator_note"] = (
        "preference rates use completed adjudications where adjudicator chose Aday 1/Aday 2 "
        "(counted as preferred B/C via recorded presentation order); other outcomes counted separately"
    )
    config = state.get("config") or {}
    counts = {
        "selected": len(items),
        "generation_a": _status_counts(gen_statuses, ("completed", "failed", "missing", "pending")),
        "annotation_b": _status_counts(b_statuses, STAGE_STATUSES),
        "annotation_c": _status_counts(c_statuses, STAGE_STATUSES),
        "pairs_completed_locked": complete_pairs,
        "pairs_incomplete": len(items) - complete_pairs,
        "compare": _status_counts(compare_statuses, COMPARE_STATUSES),
        "disagreements": disagreements,
        "flagged_items": flagged,
        "adjudication": {
            **_status_counts(adj_statuses, ADJUDICATION_STATUSES),
            "required": adjudication_required,
            "completed": len(adjudication_completed_records),
        },
    }
    agreement = build_agreement_summary(state)
    any_dry_run = any(
        bool(item["annotations"][role].get("dry_run"))
        for item in items for role in ("B", "C")
    ) or any(bool(item["adjudication"].get("dry_run")) for item in items)
    item_status = [
        {
            "question_id": item["question_id"],
            "document_id": item["document_id"],
            "field": item.get("field"),
            "status": item.get("status"),
            "statuses": item.get("statuses"),
            "flags": list(item.get("flags") or []),
            "errors": {
                role: item["annotations"][role].get("error")
                for role in ("B", "C")
                if item["annotations"][role].get("error")
            } | (
                {"adjudication": item["adjudication"].get("error")}
                if item["adjudication"].get("error") else {}
            ),
        }
        for item in items
    ]
    report = {
        "generated_at_utc": utc_now_iso(),
        "schema_version": SCHEMA_VERSION,
        "dry_run": any_dry_run or bool(config.get("dry_run")),
        "batch": {
            "seed": (state.get("batch") or {}).get("seed"),
            "target_total": (state.get("batch") or {}).get("target_total"),
            "per_field_target": (state.get("batch") or {}).get("per_field_target"),
            "selected_count": (state.get("batch") or {}).get("selected_count"),
            "shortfall": (state.get("batch") or {}).get("shortfall"),
            "field_reports": (state.get("batch") or {}).get("field_reports"),
            "shortfall_reasons": (state.get("batch") or {}).get("shortfall_reasons"),
            "field_imbalance": (state.get("batch") or {}).get("field_imbalance"),
            "human_audit": None,
        },
        "counts": counts,
        "agreement": agreement,
        "adjudication": {
            "completed": len(adjudication_completed_records),
            "required": adjudication_required,
            "preference": preference,
            "adjudicator_provider": config.get("adjudicator_provider"),
            "adjudicator_model": config.get("adjudicator_model"),
            "adjudicator_family": config.get("adjudicator_family"),
            "identities_hidden": True,
            "first_round_preserved": True,
        },
        "role_policy": (state.get("config") or {}).get("role_policy_report"),
        "items": item_status,
        "human_audit": None,
    }
    return report


# ---------------------------------------------------------------------------
# Engine / state store
# ---------------------------------------------------------------------------

class AnnotationPilot:
    """Persistent calibration pilot ledger with resumable phase methods."""

    STATE_FILENAME = "pilot_state.json"
    PAGES_FILENAME = "document_pages.json"
    RAW_LOG_FILENAME = "raw_outputs.jsonl"

    def __init__(self, out_dir: str | Path, config: PilotConfig | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or PilotConfig()
        self.state: dict[str, Any] = {}
        self.loaded_existing = False
        self._state_lock = threading.RLock()

    # -- paths -------------------------------------------------------------
    @property
    def state_path(self) -> Path:
        return self.out_dir / self.STATE_FILENAME

    @property
    def pages_path(self) -> Path:
        return self.out_dir / self.PAGES_FILENAME

    @property
    def raw_log_path(self) -> Path:
        return self.out_dir / self.RAW_LOG_FILENAME

    @property
    def reports_dir(self) -> Path:
        return self.out_dir / "reports"

    # -- persistence -------------------------------------------------------
    def _log_raw(self, entry: Mapping[str, Any]) -> None:
        with self._state_lock:
            _append_jsonl(self.raw_log_path, entry)

    def save(self) -> None:
        with self._state_lock:
            self.state["updated_at_utc"] = utc_now_iso()
            _atomic_write_json(self.state_path, self.state)

    def _recover_interrupted(self) -> None:
        recovered = 0
        for item in (self.state.get("items") or {}).values():
            for role in ("B", "C"):
                stage = item["annotations"][role]
                if stage.get("status") == "running":
                    stage.update({
                        "status": "missing",
                        "locked": False,
                        "record": None,
                        "error": "interrupted_before_persistence",
                        "error_type": "interrupted",
                    })
                    recovered += 1
            if item["compare"].get("status") == "running":
                item["compare"]["status"] = "pending"
                recovered += 1
            adj = item["adjudication"]
            if adj.get("status") == "running":
                adj.update({
                    "status": "missing",
                    "locked": False,
                    "record": None,
                    "error": "interrupted_before_persistence",
                    "error_type": "interrupted",
                })
                recovered += 1
            refresh_item_status(item)
        if recovered:
            self._log_raw({
                "event": "recovery",
                "recovered_running_stages": recovered,
                "timestamp_utc": utc_now_iso(),
            })
            self.save()

    @classmethod
    def load(cls, out_dir: str | Path) -> "AnnotationPilot":
        out = Path(out_dir)
        state_path = out / cls.STATE_FILENAME
        if not state_path.exists():
            raise PilotStateError(f"Pilot state not found: {state_path}")
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "items" not in raw:
            raise PilotStateError("Malformed pilot state file")
        config = PilotConfig.from_dict(raw.get("config") or {})
        engine = cls(out, config=config)
        engine.state = raw
        engine.loaded_existing = True
        engine._recover_interrupted()
        if engine.pages_path.exists():
            try:
                pages = json.loads(engine.pages_path.read_text(encoding="utf-8"))
            except Exception:
                pages = {}
            engine._cached_pages = normalize_document_pages(pages)
        else:
            engine._cached_pages = {}
        return engine

    # -- init --------------------------------------------------------------
    @classmethod
    def init_from_drafts(
        cls,
        drafts_payload: Any,
        out_dir: str | Path,
        *,
        config: PilotConfig | None = None,
        field_by_document: Mapping[str, Any] | None = None,
        pages_by_document: Any = None,
        pages_json_path: str | Path | None = None,
        force_reinit: bool = False,
    ) -> "AnnotationPilot":
        out = Path(out_dir)
        cfg = config or PilotConfig()
        existing_state = out / cls.STATE_FILENAME
        if existing_state.exists() and not force_reinit:
            engine = cls.load(out)
            return engine

        if pages_by_document is None and pages_json_path is not None:
            p = Path(pages_json_path)
            if p.exists():
                pages_by_document = json.loads(p.read_text(encoding="utf-8"))
        if pages_by_document is None and isinstance(drafts_payload, Mapping):
            for key in (
                "pages_by_document", "document_pages", "page_texts_by_document",
                "document_page_texts",
            ):
                if isinstance(drafts_payload.get(key), Mapping):
                    pages_by_document = drafts_payload[key]
                    break
        documents_meta = None
        if isinstance(drafts_payload, Mapping) and isinstance(drafts_payload.get("documents"), Mapping):
            documents_meta = drafts_payload["documents"]
        pages_data = normalize_document_pages(pages_by_document) if pages_by_document else {}

        entries = extract_draft_entries(drafts_payload)
        batch = select_calibration_batch(
            entries,
            per_field=cfg.per_field_target,
            target_total=cfg.target_total,
            seed=cfg.seed,
            field_by_document=field_by_document,
            documents_meta=documents_meta,
        )
        if cfg.guide_version in ("0.5", "0.6"):
            # Keep the selected sample and within-field order. Interleave for quota checks.
            groups: dict[str, list[dict[str, Any]]] = {}
            for entry in batch["selected"]:
                groups.setdefault(entry["field"], []).append(entry)
            batch["selected"] = [
                group[i] for i in range(max(map(len, groups.values()), default=0))
                for group in groups.values() if i < len(group)
            ]
            for rank, entry in enumerate(batch["selected"], 1):
                entry["rank"] = rank
            batch["selected_ids"] = [entry["question_id"] for entry in batch["selected"]]
        role_report = cfg.role_policy_report()
        if not role_report.get("valid"):
            raise RolePolicyError("; ".join(role_report.get("errors") or []))
        now = utc_now_iso()
        generated_at = None
        if isinstance(drafts_payload, Mapping):
            generated_at = drafts_payload.get("generated_at_utc") or drafts_payload.get("generated_at")
        engine = cls(out, config=cfg)
        engine.state = {
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": now,
            "updated_at_utc": now,
            "draft_source": {
                "generated_at_utc": generated_at,
                "entry_count": len(entries),
                "format": "drafts_from_model_output/run_generator_pilot JSON",
            },
            "config": {
                **cfg.to_dict(),
                "role_policy_report": role_report,
            },
            "batch": {
                "seed": batch["seed"],
                "sampler": batch["sampler"],
                "target_total": batch["target_total"],
                "per_field_target": batch["per_field_target"],
                "fields": batch["fields"],
                "eligible_pool": batch["eligible_pool"],
                "unassigned_pool_count": batch["unassigned_pool_count"],
                "unassigned_ids": batch["unassigned_ids"],
                "selected_count": batch["selected_count"],
                "shortfall": batch["shortfall"],
                "field_imbalance": batch["field_imbalance"],
                "shortfall_reasons": batch["shortfall_reasons"],
                "field_reports": batch["field_reports"],
                "selected_ids": batch["selected_ids"],
                "human_audit": None,
            },
            "items": {},
            "human_audit": None,
        }
        for selected in batch["selected"]:
            qid = selected["question_id"]
            record = selected["record"]
            meta = selected.get("meta") or {}
            page_info = _page_info_for_document(
                pages_data, selected["document_id"],
                fallback_page_count=record.get("page_count") or meta.get("page_count"),
            )
            item = {
                "question_id": qid,
                "document_id": selected["document_id"],
                "field": selected["field"],
                "question": str(record.get("question") or record.get("original_question") or ""),
                "flags": list(selected.get("flags") or []),
                "page_count": page_info["page_count"],
                "selection_rank": selected["rank"],
                "redistributed": bool(selected.get("redistributed")),
                "human_audit": None,
                "generation_a": {
                    "status": "completed",
                    "source": "drafts_json_separate_generator_session",
                    "provider": "claude",
                    "generator_model": record.get("generator_model"),
                    "generator_revision": record.get("generator_revision"),
                    "generator_family": cfg.generator_family,
                    "prompt_hash": record.get("prompt_hash"),
                    "guide_version": record.get("guide_version"),
                    "seed": record.get("seed"),
                    "draft_record": deepcopy(record),
                    "draft_entry_meta": deepcopy(meta),
                    "filter_flags": deepcopy(meta.get("filter_flags")),
                    "separate_session": True,
                    "session_isolation": {
                        "separate_from_annotators": True,
                        "shared_context_with_annotators": False,
                        "source": "drafts_from_model_output",
                    },
                    "timestamp_utc": generated_at or now,
                },
                "annotations": {
                    "B": _new_annotation_stage(),
                    "C": _new_annotation_stage(),
                },
                "compare": _new_compare_stage(),
                "adjudication": _new_adjudication_stage(),
                "status": "pending",
                "statuses": {},
            }
            refresh_item_status(item)
            engine.state["items"][qid] = item
            engine._log_raw({
                "event": "generation_a_draft",
                "question_id": qid,
                "document_id": selected["document_id"],
                "field": selected["field"],
                "generator_model": record.get("generator_model"),
                "generator_revision": record.get("generator_revision"),
                "prompt_hash": record.get("prompt_hash"),
                "separate_session": True,
                "draft_record": deepcopy(record),
                "filter_flags": deepcopy(meta.get("filter_flags")),
                "timestamp_utc": generated_at or now,
            })

        if pages_data:
            _atomic_write_json(engine.pages_path, pages_data)
        engine._cached_pages = pages_data
        engine.save()
        return engine

    # -- pages -------------------------------------------------------------
    def _resolve_pages(self, pages_by_document: Any = None) -> dict[str, dict[str, Any]]:
        if pages_by_document is not None:
            pages = normalize_document_pages(pages_by_document)
            if pages:
                _atomic_write_json(self.pages_path, pages)
                self._cached_pages = pages
            return pages
        cached = getattr(self, "_cached_pages", None)
        if cached:
            return cached
        if self.pages_path.exists():
            try:
                self._cached_pages = normalize_document_pages(
                    json.loads(self.pages_path.read_text(encoding="utf-8"))
                )
                return self._cached_pages
            except Exception:
                pass
        self._cached_pages = {}
        return self._cached_pages

    # -- phases ------------------------------------------------------------
    def run_annotator(
        self,
        role: str,
        *,
        pages_by_document: Any = None,
        provider_fn: Callable[..., Any] | None = None,
        dry_run: bool | None = None,
        force: bool = False,
        limit: int | None = None,
        workers: int = 1,
        on_item_done: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if role not in ("B", "C"):
            raise PilotError("role must be 'B' or 'C'")
        cfg = self.config
        use_dry = cfg.dry_run if dry_run is None else dry_run
        if provider_fn is None and not use_dry:
            require_live_approval()
        pages = self._resolve_pages(pages_by_document)
        summary = {
            "phase": f"run-annotator-{role}",
            "role": role,
            "attempted": 0,
            "completed": 0,
            "failed": 0,
            "missing": 0,
            "skipped_locked": 0,
            "skipped_completed": 0,
            "workers": max(1, int(workers)),
            "dry_run": bool(use_dry),
        }
        pending_items: list[dict[str, Any]] = []
        for qid in (self.state.get("batch") or {}).get("selected_ids", []):
            item = self.state["items"].get(qid)
            if item is None:
                continue
            stage = item["annotations"][role]
            if stage.get("status") == "completed" and stage.get("locked"):
                summary["skipped_locked"] += 1
                continue
            if stage.get("status") == "completed" and not force:
                summary["skipped_completed"] += 1
                continue
            if limit is not None and len(pending_items) >= limit:
                break
            pending_items.append(item)

        def _record_outcome(outcome: dict[str, Any]) -> None:
            kind = outcome.get("outcome")
            if kind in ("completed", "failed", "missing"):
                summary["attempted"] += 1
                summary[kind] += 1
            elif kind == "skipped_locked":
                summary["skipped_locked"] += 1
            elif kind == "skipped_completed":
                summary["skipped_completed"] += 1
            if on_item_done is not None:
                try:
                    on_item_done(outcome)
                except Exception:
                    pass

        if summary["workers"] <= 1 or len(pending_items) <= 1:
            for item in pending_items:
                outcome = annotate_item(
                    engine=self, role=role, item=item, pages_data=pages,
                    provider_fn=provider_fn, dry_run=use_dry, force=force,
                )
                _record_outcome(outcome)
        else:
            with ThreadPoolExecutor(max_workers=summary["workers"]) as executor:
                futures = [
                    executor.submit(
                        annotate_item,
                        engine=self, role=role, item=item, pages_data=pages,
                        provider_fn=provider_fn, dry_run=use_dry, force=force,
                    )
                    for item in pending_items
                ]
                for future in as_completed(futures):
                    try:
                        outcome = future.result()
                    except Exception as error:  # unexpected worker failure; record, never hide
                        self._log_raw({
                            "event": "annotation_worker_exception",
                            "role": role,
                            "error": redact_secrets(f"{type(error).__name__}: {error}")[:500],
                            "timestamp_utc": utc_now_iso(),
                        })
                        outcome = {"outcome": "failed", "error_type": "worker_exception"}
                    _record_outcome(outcome)
        self.state.setdefault("phase_history", []).append({
            "phase": summary["phase"],
            "at_utc": utc_now_iso(),
            "summary": {k: v for k, v in summary.items() if k != "phase"},
        })
        self.save()
        return summary

    def compare(self) -> dict[str, Any]:
        summary = {
            "phase": "compare",
            "total": 0,
            "completed": 0,
            "blocked": 0,
            "agreement": 0,
            "disagreement": 0,
            "requires_adjudication": 0,
            "flagged": 0,
        }
        for qid in (self.state.get("batch") or {}).get("selected_ids", []):
            item = self.state["items"].get(qid)
            if item is None:
                continue
            summary["total"] += 1
            stage = compare_item(item)
            if stage["status"] == "completed":
                summary["completed"] += 1
                if stage.get("agreement"):
                    summary["agreement"] += 1
                else:
                    summary["disagreement"] += 1
                if stage.get("requires_adjudication"):
                    summary["requires_adjudication"] += 1
                if stage.get("flagged"):
                    summary["flagged"] += 1
            else:
                summary["blocked"] += 1
        self.state.setdefault("phase_history", []).append({
            "phase": "compare",
            "at_utc": utc_now_iso(),
            "summary": {k: v for k, v in summary.items() if k != "phase"},
        })
        self.save()
        return summary

    def adjudicate(
        self,
        *,
        provider_fn: Callable[..., Any] | None = None,
        dry_run: bool | None = None,
        force: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        use_dry = cfg.dry_run if dry_run is None else dry_run
        if provider_fn is None and not use_dry:
            require_live_approval()
        summary = {
            "phase": "adjudicate",
            "eligible": 0,
            "attempted": 0,
            "completed": 0,
            "failed": 0,
            "missing": 0,
            "skipped_locked": 0,
            "skipped_not_required": 0,
            "blocked_not_locked": 0,
            "blocked_compare_pending": 0,
            "dry_run": bool(use_dry),
        }
        for qid in (self.state.get("batch") or {}).get("selected_ids", []):
            item = self.state["items"].get(qid)
            if item is None:
                continue
            b_stage = item["annotations"]["B"]
            c_stage = item["annotations"]["C"]
            both_locked = (
                b_stage.get("status") == "completed" and b_stage.get("locked")
                and c_stage.get("status") == "completed" and c_stage.get("locked")
            )
            compare_stage = item["compare"]
            if not both_locked:
                summary["blocked_not_locked"] += 1
                if compare_stage.get("requires_adjudication"):
                    item["adjudication"]["status"] = "blocked"
                    refresh_item_status(item)
                continue
            if compare_stage.get("status") != "completed":
                summary["blocked_compare_pending"] += 1
                continue
            if not compare_stage.get("requires_adjudication"):
                summary["skipped_not_required"] += 1
                if item["adjudication"].get("status") != "completed":
                    item["adjudication"]["status"] = "not_required"
                    refresh_item_status(item)
                continue
            summary["eligible"] += 1
            adj = item["adjudication"]
            if adj.get("status") == "completed" and adj.get("locked"):
                summary["skipped_locked"] += 1
                continue
            if adj.get("status") == "completed" and not force:
                summary["skipped_completed"] += 1
                continue
            if limit is not None and summary["attempted"] >= limit:
                continue
            outcome = adjudicate_item(
                engine=self, item=item, provider_fn=provider_fn,
                dry_run=use_dry, force=force,
            )
            kind = outcome.get("outcome")
            if kind in ("completed", "failed", "missing"):
                summary["attempted"] += 1
                summary[kind] += 1
            elif kind == "skipped_locked":
                summary["skipped_locked"] += 1
            elif kind == "skipped_completed":
                summary["skipped_completed"] += 1
        self.state.setdefault("phase_history", []).append({
            "phase": "adjudicate",
            "at_utc": utc_now_iso(),
            "summary": {k: v for k, v in summary.items() if k != "phase"},
        })
        self.save()
        return summary

    # -- reporting ---------------------------------------------------------
    def build_report(self) -> dict[str, Any]:
        return build_pilot_report(self.state)

    def status(self) -> dict[str, Any]:
        report = self.build_report()
        return {
            "out_dir": str(self.out_dir),
            "dry_run": report["dry_run"],
            "batch": report["batch"],
            "counts": report["counts"],
            "disagreements": report["counts"]["disagreements"],
            "agreement_pairs": report["agreement"]["paired_records"],
            "adjudication_completed": report["counts"]["adjudication"]["completed"],
            "human_audit": None,
            "items": report["items"],
        }

    def write_reports(self) -> dict[str, str]:
        report = self.build_report()
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        pilot_path = self.reports_dir / "pilot_report.json"
        agreement_path = self.reports_dir / "agreement_report.json"
        _atomic_write_json(pilot_path, report)
        _atomic_write_json(agreement_path, {
            "generated_at_utc": report["generated_at_utc"],
            "counts": report["counts"],
            "agreement": report["agreement"],
            "denominator": report["agreement"]["denominator"],
            "human_audit": None,
            "dry_run": report["dry_run"],
        })
        return {"pilot_report": str(pilot_path), "agreement_report": str(agreement_path)}
