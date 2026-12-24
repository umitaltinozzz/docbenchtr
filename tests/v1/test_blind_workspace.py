"""Isolated blind workspace coverage and workspace provider tests."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from docbenchtr.v1.questions import annotation_pilot as ap
from docbenchtr.v1.questions.blind_workspace import (
    GUIDE_PATH,
    WorkspaceCoverageError,
    build_isolated_workspace,
    load_guide_text,
    render_workspace_prompt,
    verify_workspace_coverage,
)
from docbenchtr.v1.questions.providers import (
    ProviderResult,
    call_agy_workspace,
    call_claude_workspace,
)


def _package(page_count=521):
    texts = {str(i): f"Sayfa {i} içeriği " + ("dolgu " * 20) for i in range(1, page_count + 1)}
    texts[str(page_count)] = "SON_SAYFA_ÖZEL_MARKER_521"
    return ap.build_blind_package(
        question="Uzun belgede son sayfadaki hüküm nedir?",
        document_id="long_doc",
        page_count=page_count,
        page_texts=texts,
    )


def test_long_document_workspace_has_every_page_without_truncation(tmp_path: Path):
    package = _package(521)
    guide = load_guide_text()
    workspace = tmp_path / "ws"
    manifest = build_isolated_workspace(package, workspace, guide_text=guide)
    assert manifest["page_count"] == 521
    assert len(manifest["included_pages"]) == 521
    assert manifest["missing_pages"] == []
    assert manifest["last_page_file"] == "pages/page-0521.txt"
    assert (workspace / "pages" / "page-0521.txt").read_text(encoding="utf-8") == "SON_SAYFA_ÖZEL_MARKER_521"
    assert len(list((workspace / "pages").glob("page-*.txt"))) == 521
    assert verify_workspace_coverage(workspace, package)["page_count"] == 521
    # Workspace exposes only the blind files, never producer fields.
    files = {p.name for p in workspace.iterdir()}
    assert files == {"GOREV.md", "SORU.json", "blind_packet.json", "pages", "pages_manifest.json"}
    soru = json.loads((workspace / "SORU.json").read_text(encoding="utf-8"))
    assert set(soru) == {"question", "document_id", "page_count", "tools_description"}
    prompt = render_workspace_prompt(package, manifest, guide_text=guide)
    assert "SON_SAYFA_ÖZEL_MARKER_521" not in prompt  # document body lives in files, not prompt
    assert "pages/page-0521.txt" in prompt
    assert len(prompt) < 12000
    ap.validate_blind_prompt(prompt, package=package)
    # Missing physical pages must raise, not silently shrink.
    bad_package = _package(10)
    del bad_package["tools"]["page_texts"]["9"]
    with pytest.raises(WorkspaceCoverageError):
        build_isolated_workspace(bad_package, tmp_path / "bad_ws", guide_text=guide)


def test_workspace_provider_wrappers_use_isolated_cwd_and_flags(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    captured = {}

    def claude_runner(cmd, **kwargs):
        captured["claude"] = (cmd, kwargs)
        payload = {
            "result": '{"decision":"accept"}',
            "modelUsage": {"claude-sonnet-5": {}},
            "usage": {"input_tokens": 12, "output_tokens": 4},
            "num_turns": 2,
            "is_error": False,
        }
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    result = call_claude_workspace("görev", workspace_dir=workspace, model="sonnet", run_fn=claude_runner)
    assert result.ok and result.model == "claude-sonnet-5"
    cmd, kwargs = captured["claude"]
    assert "--no-session-persistence" in cmd
    assert "Read,Grep,Glob" in cmd
    assert str(kwargs["cwd"]) == str(workspace)
    assert kwargs["input"] == "görev"

    def agy_runner(cmd, **kwargs):
        captured["agy"] = (cmd, kwargs)
        payload = {
            "status": "SUCCESS", "response": '{"decision":"accept"}',
            "usage": {"input_tokens": 20, "output_tokens": 5},
            "conversation_id": "conv-x", "duration_seconds": 3.2, "num_turns": 1,
        }
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    result2 = call_agy_workspace("görev", workspace_dir=workspace, model="gemini-4-neon-high", run_fn=agy_runner)
    assert result2.ok and result2.model == "gemini-4-neon-high"
    assert result2.input_tokens == 20
    cmd2, kwargs2 = captured["agy"]
    assert "--sandbox" in cmd2 and "gemini-4-neon-high" in cmd2
    assert str(kwargs2["cwd"]) == str(workspace)
    assert result2.raw_usage["sandbox"] is True


def test_live_annotation_path_builds_and_cleans_workspace(tmp_path: Path, monkeypatch):
    payload = {
        "drafts": [{
            "index": 0,
            "schema_valid": True,
            "validation_errors": [],
            "filter_flags": {"inspection_flags": []},
            "status": "pending_blind_annotation",
            "record": {
                "question_id": "q00000001", "document_id": "doc_live", "original_question": "Soru metni 1?",
                "question": "Soru metni 1?", "edit_history": [], "generator_model": "openai:gpt",
                "generator_revision": "rev", "prompt_hash": "h", "seed": 1, "guide_version": "0.2",
                "answerable": True, "question_type": "direct_fact", "difficulty": 1,
                "difficulty_reason": "x", "evidence_groups": [{"id": "A", "alternatives": [[1]]}],
                "required_claims": [{"group_id": "A", "text": "x"}], "reference_answer": "GİZLİ_CEVAP",
                "evidence_spans": [{"group_id": "A", "alternative_index": 0, "page": 1, "quote": "GİZLİ_ALINTI"}],
                "negative_evidence_pages": [], "unanswerable_reason": None, "annotations": {},
                "adjudication": None, "human_audit": None, "origin": "model_generated", "tags": [],
                "split": "unassigned", "field": "hukuk",
            },
        }],
        "pages_by_document": {"doc_live": {"page_texts": ["Sayfa 1 tam metin", "Sayfa 2 tam metin"], "page_count": 2}},
    }
    out = tmp_path / "pilot"
    engine = ap.AnnotationPilot.init_from_drafts(payload, out, config=ap.PilotConfig())
    seen = {}

    def fake_live(role, prompt, config, *, workspace_dir=None):
        assert role == "B"
        ws = Path(workspace_dir)
        seen["workspace"] = ws
        seen["prompt"] = prompt
        seen["files"] = sorted(p.name for p in ws.iterdir())
        texts = {p.name: p.read_text(encoding="utf-8") for p in (ws / "pages").glob("page-*.txt")}
        assert texts == {"page-0001.txt": "Sayfa 1 tam metin", "page-0002.txt": "Sayfa 2 tam metin"}
        assert "GİZLİ_CEVAP" not in prompt and "GİZLİ_ALINTI" not in prompt
        return ProviderResult(
            provider="claude", model="claude-sonnet-5",
            text=json.dumps({
                "decision": "accept", "question_type": "direct_fact", "answerable": True,
                "difficulty": 1, "evidence_groups": [{"id": "A", "alternatives": [[1]]}],
                "required_claims": [{"group_id": "A", "text": "x"}], "reference_answer": "x",
                "evidence_spans": [{"group_id": "A", "alternative_index": 0, "page": 1, "quote": "x"}],
                "reject_code": None, "rationale": "ok", "search_trace": ["sayfa 1"],
                "metadata": {"has_proper_name": False, "has_date": False, "has_article_number": False,
                             "paraphrase_level": 1, "requires_multi_step": False, "reasoning_steps": 1},
            }, ensure_ascii=False),
        )

    monkeypatch.setenv(ap.APPROVAL_ENV_VAR, ap.APPROVAL_ENV_VALUE)
    monkeypatch.setattr(ap, "_live_provider_call", fake_live)
    summary = engine.run_annotator("B")
    assert summary["completed"] == 1
    ws = seen["workspace"]
    assert not ws.exists()  # cleaned after use
    assert seen["files"] == ["GOREV.md", "SORU.json", "blind_packet.json", "pages", "pages_manifest.json"]
    item = engine.state["items"]["q00000001"]
    visibility = item["annotations"]["B"]["prompt_visibility"]
    assert visibility["workspace_isolated"] is True
    assert visibility["workspace_page_count"] == 2
    assert visibility["workspace_missing_pages"] == []
    assert item["annotations"]["B"]["record"]["metadata_labels"]["paraphrase_level"] == 1
