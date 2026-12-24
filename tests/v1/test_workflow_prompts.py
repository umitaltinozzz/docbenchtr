"""Model-role independence, blind prompts and safe Gemini helper (K7, K11, Ö18)."""
from __future__ import annotations

from pathlib import Path

import pytest

from docbenchtr.v1.llm.gemini import (
    GeminiClient,
    load_gemini_key,
    parse_env_file,
    redact_secrets,
)
from docbenchtr.v1.questions.workflow import (
    ModelFamilyAssignment,
    RolePolicyError,
    adjudicator_preference_stats,
    assert_prompt_blind,
    build_adjudication_prompt,
    build_answer_judge_prompt,
    build_blind_annotation_prompt,
    build_generator_prompt,
)


def test_k11_role_families_distinct_and_backbone_excluded():
    valid = ModelFamilyAssignment(
        generator="Anthropic Claude",
        annotator_b="OpenAI GPT",
        annotator_c="Google Gemini",
        adjudicator="OpenAI GPT",
        answer_judge="Google Gemini",
    )
    assert valid.validate() == []
    report = valid.report()
    assert report["valid"] is True
    assert report["adjudicator_is_b_or_c_family"] is True
    assert report["adjudicator_preference_reporting_required"] is True

    same = ModelFamilyAssignment("Claude", "Claude", "Gemini", "Claude", "Gemini")
    assert any("different families" in e for e in same.validate())
    qwen = ModelFamilyAssignment("Claude", "OpenAI", "Gemini", "Qwen3.5", "Claude")
    assert any("Qwen" in e for e in qwen.validate())


def test_k11_adjudicator_preference_rates_reported():
    stats = adjudicator_preference_stats([
        {"preferred_side": "B"}, {"preferred_side": "B"}, {"preferred_side": "C"},
        {"preferred_side": "yeni"},
    ])
    assert stats["preferred_b"] == 2 and stats["preferred_c"] == 1
    assert stats["preference_rate_b"] == pytest.approx(2 / 3)
    assert stats["preference_rate_c"] == pytest.approx(1 / 3)


def test_generator_prompt_has_schema_and_rules():
    prompt = build_generator_prompt(
        document_title="Örnek Belge", document_id="doc1",
        page_text="Sayfa 1 metni", page_numbers=[1, 2], n_questions=3, seed=42,
    )
    assert "Örnek Belge" in prompt and "document_id=doc1" in prompt
    assert "Evet/hayır sorusu yazma" in prompt
    assert "evidence_groups" in prompt
    assert "İstenen taslak sayısı: 3" in prompt
    assert "tohum: 42" in prompt.casefold() or "Tohum: 42" in prompt


def test_blind_annotation_prompt_contains_only_question_and_search_access():
    prompt = build_blind_annotation_prompt(
        question_text="Başvuru süresi kaç gündür?",
        document_id="doc1", page_count=120,
    )
    assert "Başvuru süresi kaç gündür?" in prompt
    assert "doc1" in prompt and "120" in prompt
    # Builder's secret proposal values must not be injected.
    assert "GIZLI_REFERANS_CEVAP" not in prompt
    assert "GIZLI_GEREKCE" not in prompt
    assert "Builder" not in prompt
    assert_prompt_blind(prompt, ["GIZLI_REFERANS_CEVAP", "GIZLI_GEREKCE", "gpt-6.1-terra"])
    with pytest.raises(RolePolicyError):
        assert_prompt_blind(prompt + " sızıntı GIZLI_REFERANS_CEVAP", ["GIZLI_REFERANS_CEVAP"])


def test_adjudication_prompt_anonymizes_annotators():
    prompt = build_adjudication_prompt(
        question_text="Süre nedir?",
        record_b={"annotator": "OpenAI-B-secret", "model": "gpt-secret", "decision": "accept",
                  "answerable": True, "question_type": "direct_fact",
                  "evidence_groups": [{"id": "A", "alternatives": [[1]]}],
                  "required_claims": [], "reference_answer": "x", "rationale": "b"},
        record_c={"annotator": "Google-C-secret", "model": "gemini-secret", "decision": "reject",
                  "answerable": True, "question_type": "direct_fact",
                  "evidence_groups": [{"id": "A", "alternatives": [[2]]}],
                  "required_claims": [], "reference_answer": "x", "rationale": "c"},
        document_id="doc1",
    )
    for secret in ("OpenAI-B-secret", "Google-C-secret", "gpt-secret", "gemini-secret"):
        assert secret not in prompt
    assert "Aday 1" in prompt and "Aday 2" in prompt


def test_answer_judge_prompt_is_blind_to_system_name_and_cost():
    prompt = build_answer_judge_prompt(
        question_text="Süre nedir?",
        reference_answer="15 gün",
        required_claims=[{"group_id": "A", "text": "Süre 15 gündür"}],
        provided_pages_text=[{"page": 1, "text": "15 gün"}],
        candidate_answer="15 gün",
    )
    for forbidden in ("PageIndex", "Hybrid", "maliyet_usd", "system_id", "OpenAI", "Anthropic"):
        assert forbidden not in prompt
    assert "faithfulness" in prompt and "verdict" in prompt


def test_gemini_env_reader_and_secret_redaction(tmp_path: Path):
    env_file = tmp_path / "gemini.env"
    fake_key = "AIza" + "FakeKeyForUnitTestsOnly123456789"
    env_file.write_text(f"# comment\nGEMINI_API_KEY={fake_key}\nOTHER=1\n", encoding="utf-8")
    values = parse_env_file(env_file)
    assert values["GEMINI_API_KEY"] == fake_key
    key, source = load_gemini_key(env_file)
    assert key == fake_key and source.startswith("file:")
    assert fake_key not in redact_secrets(f"error {fake_key} happened", fake_key)

    def fake_post(url, headers, payload, timeout):
        assert headers["x-goog-api-key"] == fake_key
        return {
            "candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 1},
        }

    client = GeminiClient(fake_key, model="gemini-3.5-flash-lite", post_fn=fake_post)
    response = client.generate("Merhaba")
    assert response.text == "OK"
    assert response.prompt_tokens == 7 and response.output_tokens == 1
    assert fake_key not in str(client.request_log)
    assert fake_key not in client.request_log[0]

    def failing_post(url, headers, payload, timeout):
        raise RuntimeError(f"upstream echoed {fake_key}")

    failing = GeminiClient(fake_key, post_fn=failing_post)
    with pytest.raises(RuntimeError) as exc:
        failing.generate("Merhaba")
    assert fake_key not in str(exc.value)
