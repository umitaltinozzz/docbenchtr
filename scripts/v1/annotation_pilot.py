"""CLI front-end for the resumable blind annotation calibration pilot.

Phases:
  init                        build 50-item calibration batch from drafts JSON
  run-annotator B|C           blind annotations with fresh per-item sessions
  compare                     compare locked B/C records, flag disagreements
  adjudicate                  anonymized adjudication for disagreements/flagged
  status                      print counts/status and write reports

18 Dec 2026 roles: blind annotator B = Claude CLI (isolated workspace);
blind annotator C = Gemini via official agy CLI sandbox (subscription only,
no Gemini API key); adjudicator = separate Codex session.
Live provider calls require DOCBENCHTR_ANNOTATION_PILOT_APPROVED=YES.  Use
--dry-run for offline fake providers/tests.  Secrets are never printed/logged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docbenchtr.v1.questions.compact_blind import FULL_VERSION  # noqa: E402
from docbenchtr.v1.llm.gemini import redact_secrets  # noqa: E402
from docbenchtr.v1.questions.annotation_pilot import (  # noqa: E402
    AnnotationPilot,
    ApprovalRequiredError,
    PilotConfig,
    PilotError,
    normalize_document_pages,
    utc_now_iso,
)

DEFAULT_OUT_DIR = ROOT / "data" / "v1" / "annotation_pilot"


def _read_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _apply_loaded_overrides(engine: AnnotationPilot, args: argparse.Namespace) -> None:
    """Apply optional CLI model/provider/path overrides to a loaded engine."""
    cfg = engine.config
    if getattr(args, "model", None):
        if getattr(args, "role", None) == "B":
            cfg.model_b = args.model
            engine.state["config"]["model_b"] = args.model
        elif getattr(args, "role", None) == "C":
            cfg.model_c = args.model
            engine.state["config"]["model_c"] = args.model
        elif getattr(args, "provider", None) is not None or getattr(args, "command", "") == "adjudicate":
            cfg.adjudicator_model = args.model
            engine.state["config"]["adjudicator_model"] = args.model
    if getattr(args, "provider", None):
        cfg.adjudicator_provider = args.provider
        engine.state["config"]["adjudicator_provider"] = args.provider
        family_by_provider = {"codex": "openai", "agy": "google", "claude": "anthropic"}
        cfg.adjudicator_family = family_by_provider.get(args.provider, args.provider)
        engine.state["config"]["adjudicator_family"] = cfg.adjudicator_family
        engine.state["config"]["role_policy_report"] = cfg.role_policy_report()
    if getattr(args, "adjudicator_family", None):
        cfg.adjudicator_family = args.adjudicator_family
        engine.state["config"]["adjudicator_family"] = args.adjudicator_family
        engine.state["config"]["role_policy_report"] = cfg.role_policy_report()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DocBenchTR v1 blind multi-agent annotation calibration pilot"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="select 50 new drafts and initialize ledger")
    p_init.add_argument("--lean-full", action="store_true", help="Experimental full-page subscription profile, new ledger only")
    p_init.add_argument("--drafts", required=True, help="drafts JSON (drafts_from_model_output result)")
    p_init.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_init.add_argument("--pages-json", default=None, help="JSON with document page texts/paths")
    p_init.add_argument("--doc-fields", default=None, help="JSON mapping document_id -> field")
    p_init.add_argument("--seed", type=int, default=None)
    p_init.add_argument("--guide-version", choices=("0.2", "0.3", "0.4", "0.5", "0.6"), default=None)
    p_init.add_argument("--target-total", type=int, default=50)
    p_init.add_argument("--per-field", type=int, default=10)
    p_init.add_argument("--model-b", default=None)
    p_init.add_argument("--model-c", default=None)
    p_init.add_argument("--adjudicator-provider", choices=("codex", "claude", "agy"), default=None)
    p_init.add_argument("--adjudicator-family", default=None)
    p_init.add_argument("--dry-run", action="store_true", help="offline fake providers; no approval needed")

    p_ann = sub.add_parser("run-annotator", help="run blind annotator B or C")
    p_ann.add_argument("--role", required=True, choices=("B", "C"))
    p_ann.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_ann.add_argument("--pages-json", default=None)
    p_ann.add_argument("--model", default=None)
    p_ann.add_argument("--dry-run", action="store_true")
    p_ann.add_argument("--force", action="store_true")
    p_ann.add_argument("--limit", type=int, default=None)
    p_ann.add_argument("--workers", type=int, default=1, help="safe parallel item workers (state writes are locked; locked records skipped)")

    p_both = sub.add_parser("run-both", help="run blind annotators B and C concurrently with resume")
    p_both.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_both.add_argument("--pages-json", default=None)
    p_both.add_argument("--workers-b", type=int, default=3)
    p_both.add_argument("--workers-c", type=int, default=2)
    p_both.add_argument("--limit", type=int, default=None)
    p_both.add_argument("--dry-run", action="store_true")

    p_cmp = sub.add_parser("compare", help="compare locked B/C records")
    p_cmp.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))

    p_adj = sub.add_parser(
        "adjudicate",
        help="adjudicate disagreements or flagged items",
        description=(
            "Live model adjudication is disabled by default: pilot adjudication is expected "
            "to arrive through an external decision file (import_adjudication_decisions.py). "
            "Pass --live to intentionally run a model adjudicator."
        ),
    )
    p_adj.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_adj.add_argument("--provider", choices=("codex", "claude", "agy"), default=None)
    p_adj.add_argument("--model", default=None)
    p_adj.add_argument("--adjudicator-family", default=None)
    p_adj.add_argument("--dry-run", action="store_true")
    p_adj.add_argument("--live", action="store_true", help="allow live model adjudication (explicit opt-in)")
    p_adj.add_argument("--force", action="store_true")
    p_adj.add_argument("--limit", type=int, default=None)

    p_status = sub.add_parser("status", help="print pilot status and write reports")
    p_status.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))

    return parser


def cmd_init(args: argparse.Namespace) -> dict[str, Any]:
    drafts = _read_json(args.drafts)
    field_by_document = None
    if args.doc_fields:
        raw_fields = _read_json(args.doc_fields)
        if isinstance(raw_fields, dict) and isinstance(raw_fields.get("field_by_document"), dict):
            field_by_document = raw_fields["field_by_document"]
        elif isinstance(raw_fields, dict) and isinstance(raw_fields.get("documents"), dict):
            field_by_document = {
                doc: (meta.get("field") if isinstance(meta, dict) else meta)
                for doc, meta in raw_fields["documents"].items()
            }
        elif isinstance(raw_fields, dict):
            field_by_document = raw_fields
    defaults = PilotConfig()
    if args.lean_full and (Path(args.out_dir) / "pilot_state.json").exists():
        raise PilotError("Use a fresh out-dir for --lean-full")
    config = PilotConfig(
        guide_version=args.guide_version or defaults.guide_version,
        blind_prompt_version=FULL_VERSION if args.lean_full else defaults.blind_prompt_version,
        model_b=args.model_b or defaults.model_b,
        model_c=args.model_c or defaults.model_c,
        adjudicator_provider=args.adjudicator_provider or defaults.adjudicator_provider,
        adjudicator_model=defaults.adjudicator_model,
        adjudicator_family=args.adjudicator_family or defaults.adjudicator_family,
        seed=args.seed if args.seed is not None else defaults.seed,
        target_total=args.target_total,
        per_field_target=args.per_field,
        dry_run=bool(args.dry_run),
    )
    if args.adjudicator_provider and not args.adjudicator_family:
        config.adjudicator_family = {"codex": "openai", "agy": "google", "claude": "anthropic"}[
            args.adjudicator_provider
        ]
        if args.adjudicator_provider == "agy":
            config.adjudicator_model = defaults.model_c
        elif args.adjudicator_provider == "claude":
            config.adjudicator_model = "sonnet"
    engine = AnnotationPilot.init_from_drafts(
        drafts,
        args.out_dir,
        config=config,
        field_by_document=field_by_document,
        pages_json_path=args.pages_json,
    )
    reports = engine.write_reports()
    report = engine.build_report()
    return {
        "command": "init",
        "out_dir": str(engine.out_dir),
        "created": not engine.loaded_existing,
        "batch": report["batch"],
        "role_policy": report["role_policy"],
        "human_audit": None,
        "reports": reports,
    }


def cmd_run_annotator(args: argparse.Namespace) -> dict[str, Any]:
    engine = AnnotationPilot.load(args.out_dir)
    _apply_loaded_overrides(engine, args)
    pages = _read_json(args.pages_json) if args.pages_json else None
    summary = engine.run_annotator(
        args.role,
        pages_by_document=pages,
        dry_run=True if args.dry_run else None,
        force=bool(args.force),
        limit=args.limit,
        workers=args.workers,
    )
    reports = engine.write_reports()
    return {**summary, "reports": reports, "human_audit": None}


def cmd_run_both(args: argparse.Namespace) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    engine = AnnotationPilot.load(args.out_dir)
    if args.pages_json:
        pages = normalize_document_pages(_read_json(args.pages_json))
        engine._cached_pages = pages
    else:
        engine._resolve_pages(None)
    results: dict[str, Any] = {}

    def _brief(outcome: dict[str, Any]) -> None:
        print(json.dumps({
            "event": "item_done", **{k: outcome.get(k) for k in ("role", "question_id", "outcome", "error_type")},
        }, ensure_ascii=False), flush=True)

    def _run(role: str, workers: int) -> dict[str, Any]:
        return engine.run_annotator(
            role,
            pages_by_document=None,
            dry_run=True if args.dry_run else None,
            limit=args.limit,
            workers=workers,
            on_item_done=_brief,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(_run, "B", max(1, args.workers_b)): "B",
            executor.submit(_run, "C", max(1, args.workers_c)): "C",
        }
        for future, role in futures.items():
            results[role] = future.result()
    reports = engine.write_reports()
    return {"phase": "run-both", "B": results["B"], "C": results["C"], "reports": reports, "human_audit": None}


def cmd_compare(args: argparse.Namespace) -> dict[str, Any]:
    engine = AnnotationPilot.load(args.out_dir)
    summary = engine.compare()
    reports = engine.write_reports()
    return {**summary, "reports": reports, "human_audit": None}


def cmd_adjudicate(args: argparse.Namespace) -> dict[str, Any]:
    if not args.dry_run and not getattr(args, "live", False):
        raise PilotError(
            "live adjudication requires --live; pilot decisions are imported from an "
            "external decision file via scripts/v1/import_adjudication_decisions.py"
        )
    engine = AnnotationPilot.load(args.out_dir)
    _apply_loaded_overrides(engine, args)
    summary = engine.adjudicate(
        dry_run=True if args.dry_run else None,
        force=bool(args.force),
        limit=args.limit,
    )
    if args.dry_run:
        engine.config.dry_run = True
        engine.state["config"]["dry_run"] = True
        engine.save()
    reports = engine.write_reports()
    return {**summary, "reports": reports, "human_audit": None}


def cmd_status(args: argparse.Namespace) -> dict[str, Any]:
    engine = AnnotationPilot.load(args.out_dir)
    reports = engine.write_reports()
    status = engine.status()
    status["reports"] = reports
    return status


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "init": cmd_init,
        "run-annotator": cmd_run_annotator,
        "run-both": cmd_run_both,
        "compare": cmd_compare,
        "adjudicate": cmd_adjudicate,
        "status": cmd_status,
    }
    try:
        result = handlers[args.command](args)
        _print(result)
        return 0
    except ApprovalRequiredError as error:
        print(json.dumps({
            "error": "approval_required",
            "message": redact_secrets(str(error)),
            "timestamp_utc": utc_now_iso(),
        }, ensure_ascii=False), file=sys.stderr)
        return 2
    except PilotError as error:
        print(json.dumps({
            "error": type(error).__name__,
            "message": redact_secrets(str(error)),
            "timestamp_utc": utc_now_iso(),
        }, ensure_ascii=False), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(json.dumps({
            "error": "interrupted",
            "message": "Interrupted; state saved for resumable recovery",
            "timestamp_utc": utc_now_iso(),
        }, ensure_ascii=False), file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
