"""Provider wrappers: parsing, redaction and no-network unit tests."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from docbenchtr.v1.questions.providers import (
    call_claude,
    call_codex,
    call_gemini,
    extract_json_payload,
)


def test_call_claude_parses_json_and_redacts_error():
    def runner(cmd, **kwargs):
        assert cmd[0].endswith("claude") or "claude" in cmd[0]
        assert kwargs["input"].startswith("Merhaba")
        payload = {
            "result": '{"drafts": []}', "model": "claude-sonnet", "is_error": False,
            "total_cost_usd": 0.01,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    result = call_claude("Merhaba", run_fn=runner)
    assert result.ok
    assert result.text == '{"drafts": []}'
    assert result.input_tokens == 10 and result.output_tokens == 5
    assert result.cost_usd == 0.01

    def bad_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, "", "failed with key AIzaFakeSecretForTests1234567890"
        )

    failed = call_claude("Merhaba", run_fn=bad_runner)
    assert not failed.ok
    assert "AIzaFake" not in (failed.error or "")


def test_call_codex_parses_events_and_last_message(tmp_path: Path):
    def runner(cmd, **kwargs):
        assert "-m" in cmd and "--ignore-user-config" in cmd
        # Simulate codex writing -o output is hard in fake; event text is used.
        events = [
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": '{"decision":"accept"}'}},
            {"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 6}},
        ]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(json.dumps(e) for e in events), "")

    result = call_codex("Prompt", run_fn=runner)
    assert result.ok
    assert result.text == '{"decision":"accept"}'
    assert result.input_tokens == 20 and result.output_tokens == 6


def test_call_gemini_uses_injected_client_and_rejects_fenced_json():
    class FakeGeminiClient:
        model = "gemini-3.5-flash-lite"

        def generate(self, prompt, **kwargs):
            assert "Merhaba" in prompt
            class Response:
                text = '{"ok": true}'
                model = "gemini-3.5-flash-lite"
                prompt_tokens = 7
                output_tokens = 2
                raw_usage = {"promptTokenCount": 7, "candidatesTokenCount": 2}
            return Response()

    result = call_gemini("Merhaba", client=FakeGeminiClient())
    assert result.ok and result.input_tokens == 7 and result.output_tokens == 2
    assert extract_json_payload('{"a": 1}') == {"a": 1}
    assert extract_json_payload("```json\n{\"a\": 1}\n```") is None
    assert extract_json_payload("bozuk") is None


def test_gemini_provider_error_redacts_secret():
    class FailingClient:
        model = "gemini-3.5-flash-lite"

        def generate(self, prompt, **kwargs):
            raise RuntimeError("HTTP error echoed AIzaSecretValueForTests1234567890123")

    result = call_gemini("Merhaba", client=FailingClient())
    assert not result.ok
    assert "AIzaSecretValue" not in (result.error or "")
