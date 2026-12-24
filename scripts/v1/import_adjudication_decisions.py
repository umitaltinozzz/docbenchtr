"""Import adjudicator decisions from an anonymized decision file into pilot state.

The adjudicator (separate Codex session) writes `adjudicator_decisions.json`
using the packet ids from the anonymous entry file. This script validates every
decision, maps anonymized candidates via the coordinator-only mapping, builds a
locked adjudication record and saves state. It never calls a model, never changes
locked first-round B/C records and never writes human_audit decisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docbenchtr.v1.questions import annotation_pilot as ap
from docbenchtr.v1.questions.annotation import adjudicate


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_decision_payload(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if path.is_dir():
        entries: list[dict[str, Any]] = []
        meta: dict[str, Any] = {"source_dir": str(path)}
        for file in sorted(path.glob("*.json")):
            if file.name.endswith(".template.json"):
                continue
            raw = json.loads(file.read_text("utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("decisions"), list):
                entries.extend(raw["decisions"])
                for key in ("adjudicator", "schema_version"):
                    if key in raw and key not in meta:
                        meta[key] = raw[key]
            elif isinstance(raw, list):
                entries.extend(raw)
            else:
                raise ValueError(f"Unsupported decisions file shape: {file}")
        return entries, meta
    raw = json.loads(path.read_text("utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("decisions"), list):
        meta = {k: raw.get(k) for k in ("schema_version", "adjudicator") if k in raw}
        return list(raw["decisions"]), meta
    if isinstance(raw, list):
        return list(raw), {}
    if isinstance(raw, dict):
        # Mapping packet_id -> decision object.
        entries = []
        for packet_id, value in raw.items():
            if isinstance(value, dict):
                entries.append({**value, "packet_id": value.get("packet_id") or packet_id})
        if entries:
            return entries, {}
    raise ValueError(f"Unsupported decisions file shape: {path}")


def _coordinator_paths(coordinator_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(coordinator_dir.glob("*.json")):
        payload = json.loads(path.read_text("utf-8"))
        packet_id = payload.get("packet_id") or path.stem
        out[str(packet_id)] = {**payload, "_path": str(path)}
    return out


def import_decisions(
    out_dir: Path,
    decisions_path: Path,
    *,
    adjudicator_name: str = "bagimsiz-hakem",
    adjudicator_family: str = "other_codex",
    require_all: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    state_path = out_dir / "pilot_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Pilot state not found: {state_path}")
    state = json.loads(state_path.read_text("utf-8"))
    coordinator = _coordinator_paths(out_dir / "adjudication_packets" / "coordinator")
    entries, file_meta = _load_decision_payload(decisions_path)
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []
    if not isinstance(entries, list):
        errors.append({"packet_id": None, "error": "decisions must be a list"})
        entries = []
    if not coordinator:
        errors.append({"packet_id": None, "error": "coordinator directory is empty or missing"})
    seen: set[str] = set()
    prepared: list[dict[str, Any]] = []
    for index, raw in enumerate(entries):
        if not isinstance(raw, Mapping):
            errors.append({"packet_id": None, "index": index, "error": "decision entry is not an object"})
            continue
        packet_id = raw.get("packet_id")
        if not packet_id and raw.get("question_id"):
            cand = f"adj_{raw['question_id']}"
            if cand in coordinator:
                packet_id = cand
        if not isinstance(packet_id, str) or packet_id not in coordinator:
            errors.append({"packet_id": packet_id, "question_id": raw.get("question_id"), "error": "unknown packet_id"})
            continue
        if packet_id in seen:
            errors.append({"packet_id": packet_id, "error": "duplicate packet_id in decisions"})
            continue
        seen.add(packet_id)
        coord = coordinator[packet_id]
        question_id = coord.get("question_id")
        if raw.get("question_id") not in (None, question_id):
            errors.append({"packet_id": packet_id, "error": f"question_id mismatch: {raw.get('question_id')!r} != {question_id!r}"})
            continue
        if not isinstance(raw.get("rationale"), str) or not raw.get("rationale", "").strip():
            errors.append({"packet_id": packet_id, "error": "rationale is required and must be non-empty"})
            continue
        validated, validation_error = ap._validate_adjudication_output(raw)
        if validation_error or validated is None:
            errors.append({"packet_id": packet_id, "error": validation_error or "invalid output"})
            continue
        # Verify the anonymous prompt file matches the coordinator hash.
        anon_file = out_dir / "adjudication_packets" / "anon" / f"{packet_id}.md"
        if not anon_file.is_file():
            errors.append({"packet_id": packet_id, "error": "missing anonymous packet"})
            continue
        prompt_text = anon_file.read_text("utf-8").rstrip("\n")
        if hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() != coord.get("prompt_sha256"):
            errors.append({"packet_id": packet_id, "error": "anonymous prompt hash mismatch; re-export packets before import"})
            continue
        prepared.append({
            "packet_id": packet_id,
            "coord": coord,
            "raw": plain_decision_raw(raw),
            "validated": validated,
            "question_id": question_id,
        })
    missing = sorted(set(coordinator) - seen)
    if require_all and missing:
        errors.append({"packet_id": None, "error": f"missing decisions for {len(missing)} packet(s): {missing[:10]}"})
    if errors:
        return {
            "imported": 0, "skipped_locked": 0, "skipped_existing": 0, "dry_run": bool(dry_run),
            "packet_count": len(coordinator), "decision_entries": len(entries),
            "missing_packets": missing, "errors": errors, "warnings": warnings,
            "applied": [], "human_audit": None,
        }
    imported = 0
    skipped_locked = 0
    skipped_existing = 0
    applied: list[dict[str, Any]] = []
    config = state.get("config") or {}
    items = state.get("items") or {}
    for entry in prepared:
        packet_id = entry["packet_id"]
        coord = entry["coord"]
        qid = entry["question_id"]
        item = items.get(qid)
        if not item:
            errors.append({"packet_id": packet_id, "error": "item not found in state"})
            continue
        b_stage = item["annotations"]["B"]
        c_stage = item["annotations"]["C"]
        if not (b_stage.get("status") == "completed" and b_stage.get("locked")
                and c_stage.get("status") == "completed" and c_stage.get("locked")):
            errors.append({"packet_id": packet_id, "question_id": qid, "error": "B/C records are not both locked"})
            continue
        if (item.get("compare") or {}).get("status") != "completed" or not (item.get("compare") or {}).get("requires_adjudication"):
            errors.append({"packet_id": packet_id, "question_id": qid, "error": "compare is not completed/requires_adjudication"})
            continue
        adj_stage = item["adjudication"]
        if adj_stage.get("status") == "completed" and adj_stage.get("locked"):
            skipped_locked += 1
            warnings.append(f"{packet_id}: adjudication already locked; skipped")
            applied.append({"packet_id": packet_id, "question_id": qid, "outcome": "skipped_locked"})
            continue
        order = ap.adjudication_presentation_order(qid, int(config.get("seed", 0)))
        if coord.get("presentation_order") and coord["presentation_order"] != order:
            errors.append({"packet_id": packet_id, "question_id": qid, "error": "coordinator presentation_order does not match deterministic order"})
            continue
        validated = entry["validated"]
        preferred_raw = validated["preferred_side"]
        if preferred_raw in ("Aday 1", "Aday 2"):
            preferred_label = preferred_raw
            preferred_side = order[0] if preferred_raw == "Aday 1" else order[1]
        else:
            preferred_label = preferred_raw or "yeni"
            preferred_side = "yeni"
        raw = entry["raw"]
        # Anonymous packet layout alone cannot establish reviewer independence.
        prior_context = raw.get("prior_context")
        adjudicator_model = str(raw.get("adjudicator") or file_meta.get("adjudicator") or adjudicator_name)
        timestamp = utc_now_iso()
        record = adjudicate(
            b_stage["record"],
            c_stage["record"],
            adjudicator_model=adjudicator_model,
            decision=validated["decision"],
            rationale=validated["rationale"],
            final_evidence_groups=validated["final_evidence_groups"],
            final_question_type=validated["final_question_type"],
            final_answerable=validated["final_answerable"],
            presentation_order=order,
            timestamp=timestamp,
        )
        record.update({
            "preferred_side": preferred_side,
            "preferred_label": preferred_label,
            "candidate_mapping": {"Aday 1": order[0], "Aday 2": order[1]},
            "reject_code": validated["reject_code"],
            "final_required_claims": validated["final_required_claims"],
            "final_reference_answer": validated["final_reference_answer"],
            "adjudicator_provider": "external_file",
            "adjudicator_family": adjudicator_family,
            "model": adjudicator_model,
            "model_revision": adjudicator_model,
            "prompt_hash": coord.get("prompt_sha256"),
            "prompt_version": config.get("adjudication_prompt_version"),
            "prompt_visibility": {
                "role": "adjudicator",
                "visible_fields": ["question", "document_id", "tools.description", "Aday 1", "Aday 2"],
                "hidden_fields": ["annotator_identity", "model_identity", "provider", "builder_proposal"],
                "anonymized": True,
                "presentation_order_recorded": True,
                "identities_hidden": False if prior_context else raw.get("identities_hidden"),
                "independent_fresh_session": False if prior_context else raw.get("independent_fresh_session"),
                "prior_context": prior_context,
                "source": "external_adjudicator_session_file",
            },
            "idempotency_key": hashlib.sha256(
                ("import|" + packet_id + "|" + str(coord.get("prompt_sha256")) + "|" + validated["decision"] + "|" + validated["rationale"]).encode("utf-8")
            ).hexdigest(),
            "locked": True,
            "locked_at": timestamp,
            "session_id": None,
            "source": "imported_adjudication_decision_file",
            "decision_file": str(decisions_path),
            "imported_at": timestamp,
        })
        if not dry_run:
            adj_stage.update({
                "status": "completed",
                "locked": True,
                "record": record,
                "locked_at": timestamp,
                "error": None,
                "error_type": None,
                "prompt_hash": coord.get("prompt_sha256"),
                "prompt_version": config.get("adjudication_prompt_version"),
                "prompt_visibility": record["prompt_visibility"],
                "presentation_order": order,
                "preferred_label": preferred_label,
                "preferred_side": preferred_side,
                "adjudicator_provider": "external_file",
                "adjudicator_model": adjudicator_model,
                "model_revision": adjudicator_model,
                "raw_stdout": None,
                "parsed": validated,
                "latency_seconds": 0.0,
                "input_tokens": None,
                "output_tokens": None,
                "cost_usd": 0.0,
                "raw_usage": {"source": "external_adjudicator_file"},
                "session": None,
                "finished_at_utc": timestamp,
                "locked_at": timestamp,
                "dry_run": False,
                "source": "imported_adjudication_decision_file",
            })
            ap.refresh_item_status(item)
            state.setdefault("phase_history", []).append({
                "phase": "import-adjudications",
                "at_utc": timestamp,
                "summary": {"question_id": qid, "packet_id": packet_id, "decision": validated["decision"]},
            })
            state.setdefault("_raw_events", [])
        imported += 1
        applied.append({
            "packet_id": packet_id,
            "question_id": qid,
            "outcome": "imported" if not dry_run else "would_import",
            "decision": validated["decision"],
            "preferred_label": preferred_label,
            "preferred_side": preferred_side,
        })
    if errors:
        return {
            "imported": imported, "skipped_locked": skipped_locked, "skipped_existing": skipped_existing,
            "dry_run": bool(dry_run), "packet_count": len(coordinator), "decision_entries": len(entries),
            "missing_packets": missing, "errors": errors, "warnings": warnings,
            "applied": applied, "human_audit": None,
        }
    if not dry_run and imported:
        raw_log = out_dir / "raw_outputs.jsonl"
        with raw_log.open("a", encoding="utf-8") as handle:
            for entry in prepared:
                if any(a["packet_id"] == entry["packet_id"] and a["outcome"] == "imported" for a in applied):
                    handle.write(json.dumps({
                        "event": "adjudication_import",
                        "role": "adjudicator",
                        "question_id": entry["question_id"],
                        "packet_id": entry["packet_id"],
                        "decision": entry["validated"]["decision"],
                        "source": "imported_adjudication_decision_file",
                        "decision_file": str(decisions_path),
                        "timestamp_utc": utc_now_iso(),
                    }, ensure_ascii=False) + "\n")
        state["updated_at_utc"] = utc_now_iso()
        state["human_audit"] = None
        tmp = state_path.with_name(state_path.name + ".tmp")
        tmp.write_text(json.dumps(ap._sanitize_value(state), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(state_path)
    return {
        "imported": imported,
        "skipped_locked": skipped_locked,
        "skipped_existing": skipped_existing,
        "dry_run": bool(dry_run),
        "packet_count": len(coordinator),
        "decision_entries": len(entries),
        "missing_packets": missing,
        "errors": errors,
        "warnings": warnings,
        "applied": applied,
        "human_audit": None,
    }


def plain_decision_raw(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {str(k): v for k, v in raw.items() if k in {
        "prior_context", "identities_hidden", "independent_fresh_session",
        "packet_id", "question_id", "decision", "rationale", "preferred_side",
        "final_question_type", "final_answerable", "final_evidence_groups",
        "final_required_claims", "final_reference_answer", "reject_code", "adjudicator",
    }}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "v1" / "annotation_pilot" / "gpt_pilot50_live"))
    parser.add_argument("--decisions", required=True, help="adjudicator_decisions.json (or directory of JSON files)")
    parser.add_argument("--adjudicator-name", default="bagimsiz-hakem")
    parser.add_argument("--adjudicator-family", default="other_codex")
    parser.add_argument("--require-all", action="store_true", help="abort unless every packet has a decision")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = import_decisions(
        Path(args.out_dir), Path(args.decisions),
        adjudicator_name=args.adjudicator_name,
        adjudicator_family=args.adjudicator_family,
        require_all=bool(args.require_all),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps({k: v for k, v in result.items() if k != "applied"}, ensure_ascii=False, indent=2))
    if result.get("applied"):
        print(json.dumps({"applied": result["applied"]}, ensure_ascii=False, indent=2))
    if result.get("errors"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
