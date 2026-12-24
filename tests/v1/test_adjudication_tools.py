"""Tests for anonymous adjudication packet export and decision import."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docbenchtr.v1.questions import annotation_pilot as ap
from docbenchtr.v1.questions.annotation import lock_annotation, new_blind_record
from scripts.v1.export_adjudication_packets import export_packets
from scripts.v1.import_adjudication_decisions import import_decisions


def _locked(role: str, qid: str, *, decision: str = "accept", qtype: str = "direct_fact") -> dict:
    record = new_blind_record(
        annotator=role,
        question_id=qid,
        decision=decision,
        question_type=qtype,
        answerable=True,
        difficulty=1,
        evidence_groups=[{"id": "A", "alternatives": [[1]]}],
        required_claims=[{"group_id": "A", "text": f"{role} iddiası"}],
        reference_answer=f"{role} cevabı",
        evidence_spans=[{"group_id": "A", "alternative_index": 0, "page": 1, "quote": "metin"}],
        reject_code=None,
        rationale="gerekçe",
        search_trace=["sayfa 1"],
    )
    return lock_annotation(record)


def _state() -> dict:
    qid = "q12345678"
    b = _locked("B", qid)
    c = _locked("C", qid, qtype="cross_section")
    item = {
        "question_id": qid,
        "document_id": "doc1",
        "field": "hukuk",
        "question": "Soru metni?",
        "flags": [],
        "page_count": 2,
        "selection_rank": 1,
        "redistributed": False,
        "human_audit": None,
        "generation_a": {
            "status": "completed",
            "draft_record": {
                "question_id": qid,
                "document_id": "doc1",
                "question": "Soru metni?",
                "answerable": True,
                "question_type": "direct_fact",
                "evidence_groups": [{"id": "A", "alternatives": [[1]]}],
                "required_claims": [{"group_id": "A", "text": "x"}],
                "reference_answer": "x",
            },
        },
        "annotations": {
            "B": {"status": "completed", "locked": True, "record": b},
            "C": {"status": "completed", "locked": True, "record": c},
        },
        "compare": ap._new_compare_stage(),
        "adjudication": ap._new_adjudication_stage(),
        "status": "pending",
        "statuses": {},
    }
    state = {
        "schema_version": ap.SCHEMA_VERSION,
        "created_at_utc": "2026-12-18T00:00:00+00:00",
        "updated_at_utc": "2026-12-18T00:00:00+00:00",
        "draft_source": "test",
        "config": ap.PilotConfig().to_dict(),
        "batch": {"seed": ap.PilotConfig().seed, "selected_ids": [qid]},
        "items": {qid: item},
        "human_audit": None,
        "phase_history": [],
    }
    ap.compare_item(item)
    assert item["compare"]["status"] == "completed"
    assert item["compare"]["requires_adjudication"] is True
    return state


def test_export_creates_anonymous_entry_and_import_locks_decision(tmp_path: Path):
    out = tmp_path / "live"
    out.mkdir()
    state = _state()
    (out / "pilot_state.json").write_text(json.dumps(state, ensure_ascii=False), "utf-8")
    result = export_packets(out / "pilot_state.json", out / "adjudication_packets", pages_json=None)
    assert result["packet_count"] == 1
    entry = Path(result["entry_file"]).read_text("utf-8")
    assert "Aday 1" in entry and "adj_q12345678" in entry
    for forbidden in ("claude", "anthropic", "gemini", "openai", "gpt-"):
        assert forbidden not in entry.casefold()
    anon = (out / "adjudication_packets" / "anon" / "adj_q12345678.md").read_text("utf-8")
    assert '"label": "Aday 1"' in anon and '"label": "Aday 2"' in anon
    assert '"annotator"' not in anon
    template = json.loads((out / "adjudication_packets" / "adjudicator_decisions.template.json").read_text("utf-8"))
    assert template["decisions"][0]["packet_id"] == "adj_q12345678"

    # Template with empty decision must fail validation, not silently import.
    bad = import_decisions(out, out / "adjudication_packets" / "adjudicator_decisions.template.json")
    assert bad["imported"] == 0 and bad["errors"]

    decisions = {
        "schema_version": "adjudication-decisions-v1",
        "adjudicator": "bagimsiz-hakem",
        "decisions": [{
            "packet_id": "adj_q12345678",
            "question_id": "q12345678",
            "decision": "edit",
            "prior_context": "prior comparison",
            "rationale": "Kanıt sayfası düzeltildi.",
            "preferred_side": "Aday 2",
            "final_question_type": "direct_fact",
            "final_answerable": True,
            "final_evidence_groups": [{"id": "A", "alternatives": [[2]]}],
            "final_required_claims": [{"group_id": "A", "text": "düzeltilmiş iddia"}],
            "final_reference_answer": "düzeltilmiş cevap",
            "reject_code": None,
        }],
    }
    decision_file = out / "adjudicator_decisions.json"
    decision_file.write_text(json.dumps(decisions, ensure_ascii=False), "utf-8")
    before_b = copy.deepcopy(state["items"]["q12345678"]["annotations"]["B"]["record"])
    before_c = copy.deepcopy(state["items"]["q12345678"]["annotations"]["C"]["record"])
    dry = import_decisions(out, decision_file, dry_run=True)
    assert dry["imported"] == 1 and dry["dry_run"] is True
    assert import_decisions(out, decision_file, require_all=True)["imported"] == 1
    saved = json.loads((out / "pilot_state.json").read_text("utf-8"))
    item = saved["items"]["q12345678"]
    assert item["adjudication"]["status"] == "completed" and item["adjudication"]["locked"] is True
    rec = item["adjudication"]["record"]
    assert rec["prompt_visibility"]["independent_fresh_session"] is False
    assert rec["prompt_visibility"]["identities_hidden"] is False
    assert rec["decision"] == "edit" and rec["preferred_label"] == "Aday 2"
    assert rec["final_evidence_groups"] == [{"id": "A", "alternatives": [[2]]}]
    assert rec["anonymized"] is True and rec["first_round_preserved"] is True
    assert rec["source"] == "imported_adjudication_decision_file"
    assert item["annotations"]["B"]["record"] == before_b
    assert item["annotations"]["C"]["record"] == before_c
    assert item["status"] == "complete"
    assert saved["human_audit"] is None and item["human_audit"] is None
    # Idempotent re-import skips locked adjudication.
    again = import_decisions(out, decision_file)
    assert again["imported"] == 0 and again["skipped_locked"] == 1

    # Missing decision with require_all aborts without state change.
    partial = {"decisions": []}
    partial_file = out / "partial.json"
    partial_file.write_text(json.dumps(partial), "utf-8")
    missing = import_decisions(out, partial_file, require_all=True)
    assert missing["imported"] == 0 and missing["errors"]


def test_import_rejects_unknown_packet_and_mismatched_prompt_hash(tmp_path: Path):
    out = tmp_path / "live"
    out.mkdir()
    (out / "pilot_state.json").write_text(json.dumps(_state(), ensure_ascii=False), "utf-8")
    export_packets(out / "pilot_state.json", out / "adjudication_packets", pages_json=None)
    decisions = {
        "decisions": [{
            "packet_id": "adj_unknown",
            "decision": "accept",
            "rationale": "x",
            "preferred_side": None,
        }]
    }
    file = out / "d.json"
    file.write_text(json.dumps(decisions), "utf-8")
    res = import_decisions(out, file)
    assert res["imported"] == 0 and any("unknown packet_id" in e["error"] for e in res["errors"])
    # Tamper an anonymous prompt file: hash check must block import.
    anon = out / "adjudication_packets" / "anon" / "adj_q12345678.md"
    anon.write_text(anon.read_text("utf-8") + "\nEK", encoding="utf-8")
    good = {"decisions": [{
        "packet_id": "adj_q12345678", "question_id": "q12345678",
        "decision": "accept", "rationale": "gerekçe", "preferred_side": None,
    }]}
    file.write_text(json.dumps(good), "utf-8")
    res2 = import_decisions(out, file)
    assert res2["imported"] == 0 and any("hash mismatch" in e["error"] for e in res2["errors"])
