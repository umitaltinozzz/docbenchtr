"""Offline regression checks. No subscription, network or GPU required."""

import json
import pytest

from docbenchtr.v1.questions.annotation_pilot import build_blind_package
from docbenchtr.v1.questions.compact_blind import (
    concordance,
    directed_search,
    needs_review,
    parse,
    runner,
)


def package():
    return build_blind_package(
        question="Yürürlük tarihi nedir?",
        document_id="test",
        page_count=521,
        page_texts=["ön söz"] * 520 + ["Yürürlüğe giriş 1998"],
    )


def test_end_of_document_and_independent_terms():
    calls = []

    def ask(stage, prompt):
        calls.append(stage)
        if stage == "terms":
            assert "1998" not in prompt
            return '{"terms":["giriş"]}'
        assert "1998" in prompt
        return '{"full_review":true}'

    result, aid = directed_search(package(), ask)
    assert calls == ["terms", "answer"]
    assert (
        result["full_review"] and aid["searched_pages"] == 521 and 521 in aid["windows"]
    )
    assert needs_review(result, aid)


def test_no_partial_scan():
    data = package()
    del data["tools"]["page_texts"]["521"]
    with pytest.raises(ValueError, match="Incomplete"):
        directed_search(data, lambda *_: pytest.fail("should not call model"))


def test_windows_bounded_and_no_inferred_absence():
    aid = concordance("sağlık", ["sağlık " * 500] * 50 + [""])
    assert len(aid["windows"]) == 8 and aid["matched_pages"] == 50
    assert max(map(len, aid["windows"].values())) <= 800
    assert aid["empty_pages"] == [51]
    assert needs_review({"decision": "accept", "answerable": False}, aid)


def test_verbatim_check():
    record = dict(
        decision="accept",
        question_type="direct_fact",
        answerable=True,
        reference_answer="1998",
        metadata_labels={"has_date": False},
        required_claims=[{"group_id": "A", "text": "1998"}],
        evidence_groups=[dict(id="A", alternatives=[[1]])],
        evidence_spans=[dict(group_id="A", alternative_index=0, page=1, quote="1998")],
    )
    aid = concordance("1998", ["1998"])
    assert not needs_review(record, aid)
    record["evidence_spans"][0]["quote"] = "1999"
    assert needs_review(record, aid)


def test_ambiguous_result_rejected():
    block = '```json\n{"terms":["tarih"]}\n```'
    assert parse(block) == {"terms": ["tarih"]}
    with pytest.raises(json.JSONDecodeError):
        parse(block + block)


def test_no_api_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.setattr("subprocess.run", lambda args, env: env)
    env = runner(["dummy"])
    assert "GEMINI_API_KEY" not in env and "ANTHROPIC_API_KEY" not in env


def test_full_profile_is_opt_in_and_retains_document(monkeypatch, tmp_path):
    from docbenchtr.v1.questions import annotation_pilot as ap
    from docbenchtr.v1.questions.compact_blind import FULL_VERSION, lean_prompt

    assert ap.PilotConfig().blind_prompt_version != FULL_VERSION
    cfg = ap.PilotConfig.from_dict(
        ap.PilotConfig(blind_prompt_version=FULL_VERSION).to_dict()
    )
    assert cfg.blind_prompt_version == FULL_VERSION
    data = package()
    manifest = ap.build_isolated_workspace(data, tmp_path)
    prompt = lean_prompt(ap.render_workspace_prompt(data, manifest))
    ap.validate_blind_prompt(prompt, package=data)
    assert "1998" not in prompt
    assert "1998" in (tmp_path / "pages/page-0521.txt").read_text("utf8")
    monkeypatch.setenv(ap.APPROVAL_ENV_VAR, "YES")
    monkeypatch.setattr(
        ap, "full_call", lambda role, prompt, workspace, model: (role, model, workspace)
    )
    for role, model in (("B", cfg.model_b), ("C", cfg.model_c)):
        assert ap._live_provider_call(role, prompt, cfg, workspace_dir=tmp_path) == (
            role,
            model,
            tmp_path,
        )


def test_live_gate(monkeypatch, tmp_path):
    from docbenchtr.v1.questions import annotation_pilot as ap
    from docbenchtr.v1.questions.compact_blind import full_call, invoke

    monkeypatch.delenv(ap.APPROVAL_ENV_VAR, raising=False)
    with pytest.raises(ap.ApprovalRequiredError):
        full_call("B", "test", tmp_path, "sonnet")
    with pytest.raises(ap.ApprovalRequiredError):
        invoke("C", "test", "test")


@pytest.mark.parametrize(
    "model,effort", [("claude-haiku-4-5-20251001", False), ("sonnet", True), ("claude-sonnet-5-5", True)]
)
def test_lean_claude_selects_supported_flags(monkeypatch, tmp_path, model, effort):
    import subprocess
    from docbenchtr.v1.questions import annotation_pilot as ap, compact_blind as compact

    monkeypatch.setenv(ap.APPROVAL_ENV_VAR, "YES")

    def record(cmd, **kwargs):
        assert cmd[cmd.index("--model") + 1] == model
        assert ("--effort" in cmd) == effort
        if effort:
            assert cmd[cmd.index("--effort") + 1] == ("high" if model == "claude-sonnet-5-5" else "low")
        assert "--strict-mcp-config" in cmd and "--disable-slash-commands" in cmd
        assert kwargs["cwd"] == str(tmp_path)
        return subprocess.CompletedProcess(
            cmd, 0, json.dumps({"result": "OK", "modelUsage": {model: {}}}), ""
        )

    monkeypatch.setattr(compact, "runner", record)
    assert compact.full_call("B", "test", tmp_path, model).model == model
