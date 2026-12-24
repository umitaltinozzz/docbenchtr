"""Official provider wrappers for generator A, blind annotators B/C and judges.

* Claude Code CLI (Anthropic) is generator A.
* Codex CLI (OpenAI) is blind annotator B.
* Gemini API with key from local gemini.env is blind annotator C / judge.
No secrets are logged; provider errors are redacted.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from ..llm.gemini import GeminiClient, load_gemini_key, redact_secrets


@dataclass
class ProviderResult:
    provider: str
    model: str
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    latency_seconds: float | None = None
    raw_usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "text": self.text,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "latency_seconds": self.latency_seconds,
            "raw_usage": self.raw_usage,
            "error": self.error,
        }


def _sanitize(text: Any, limit: int = 1000) -> str:
    value = redact_secrets(str(text or ""))
    return value[:limit]


def _run_cli(
    cmd: list[str],
    *,
    input_text: str | None = None,
    cwd: str | None = None,
    timeout: float = 600,
    run_fn: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict[str, Any]:
    exe = shutil.which(cmd[0]) or cmd[0]
    full = [exe] + cmd[1:]
    started = time.perf_counter()
    runner = run_fn or (lambda *args, **kwargs: subprocess.run(*args, **kwargs))
    try:
        completed = runner(
            full,
            cwd=cwd,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return {
            "exit_code": completed.returncode,
            "stdout": completed.stdout or "",
            "stderr": completed.stderr or "",
            "timed_out": False,
            "elapsed": time.perf_counter() - started,
        }
    except subprocess.TimeoutExpired as error:
        return {
            "exit_code": None,
            "stdout": (error.stdout or "") if isinstance(error.stdout, str) else "",
            "stderr": (error.stderr or "") if isinstance(error.stderr, str) else "",
            "timed_out": True,
            "elapsed": time.perf_counter() - started,
            "error": "timeout",
        }
    except Exception as error:
        return {
            "exit_code": None,
            "stdout": "",
            "stderr": _sanitize(f"{type(error).__name__}: {error}"),
            "timed_out": False,
            "elapsed": time.perf_counter() - started,
            "error": type(error).__name__,
        }


def _last_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    stripped = (text or "").strip()
    for start in range(len(stripped) - 1, -1, -1):
        if stripped[start] != "{":
            continue
        try:
            value, end = decoder.raw_decode(stripped[start:])
        except Exception:
            continue
        if isinstance(value, dict) and not stripped[start + end:].strip():
            return value
    return None


def _claude_cli_error(stdout: str, stderr: str, fallback: str) -> str:
    """Extract the human-readable Claude CLI error from JSON stdout if present."""
    parsed = _last_json_object(stdout or "")
    if isinstance(parsed, dict):
        message = parsed.get("result") or parsed.get("error") or parsed.get("message")
        status = parsed.get("api_error_status")
        if message:
            text = str(message)
            if status is not None and str(status) not in text:
                text = f"{text} (status={status})"
            return _sanitize(text, 500)
    return _sanitize(stderr or stdout or fallback, 500)


def call_claude(
    prompt: str,
    *,
    model: str = "sonnet",
    timeout: float = 600,
    run_fn: Callable[..., subprocess.CompletedProcess] | None = None,
) -> ProviderResult:
    """Call Claude Code CLI non-interactively; prompt is sent via stdin."""
    command = [
        "claude", "-p",
        "--model", model,
        "--output-format", "json",
        "--no-session-persistence",
    ]
    result = _run_cli(command, input_text=prompt, cwd=tempfile.gettempdir(), timeout=timeout, run_fn=run_fn)
    latency = result["elapsed"]
    if result.get("timed_out"):
        return ProviderResult("claude", model, "", latency_seconds=latency, error="timeout")
    if result["exit_code"] != 0:
        return ProviderResult(
            "claude", model, "",
            latency_seconds=latency,
            error=_claude_cli_error(result["stdout"], result["stderr"], f"exit_{result['exit_code']}"),
        )
    parsed = _last_json_object(result["stdout"])
    if not parsed:
        return ProviderResult("claude", model, "", latency_seconds=latency, error="unparseable_cli_json")
    if parsed.get("is_error"):
        return ProviderResult("claude", model, "", latency_seconds=latency, error=_claude_cli_error(result["stdout"], result["stderr"], "claude_cli_error"))
    text = str(parsed.get("result") or "")
    usage = parsed.get("usage") or {}
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    model_usage = parsed.get("modelUsage") or {}
    reported_models = sorted(model_usage.keys()) if isinstance(model_usage, dict) else []
    actual_model = parsed.get("model") or (reported_models[0] if reported_models else model)
    raw_usage = dict(usage) if isinstance(usage, dict) else {}
    raw_usage["reported_models"] = reported_models
    raw_usage["num_turns"] = parsed.get("num_turns")
    raw_usage["duration_ms"] = parsed.get("duration_ms")
    return ProviderResult(
        "claude", str(actual_model), text,
        input_tokens=int(input_tokens) if isinstance(input_tokens, int) else None,
        output_tokens=int(output_tokens) if isinstance(output_tokens, int) else None,
        cost_usd=parsed.get("total_cost_usd"),
        latency_seconds=latency,
        raw_usage=raw_usage,
        error=None if text else "empty_result",
    )


def call_claude_workspace(
    prompt: str,
    *,
    workspace_dir: str | Path,
    model: str = "sonnet",
    timeout: float = 900,
    run_fn: Callable[..., subprocess.CompletedProcess] | None = None,
) -> ProviderResult:
    """Blind Claude CLI session confined to a fresh read-only workspace."""
    command = [
        "claude", "-p",
        "--model", model,
        "--output-format", "json",
        "--no-session-persistence",
        "--tools", "Read,Grep,Glob",
        "--allowedTools", "Read,Grep,Glob",
    ]
    result = _run_cli(
        command, input_text=prompt, cwd=str(workspace_dir), timeout=timeout, run_fn=run_fn
    )
    latency = result["elapsed"]
    if result.get("timed_out"):
        return ProviderResult("claude", model, "", latency_seconds=latency, error="timeout")
    if result["exit_code"] != 0:
        return ProviderResult(
            "claude", model, "",
            latency_seconds=latency,
            error=_claude_cli_error(result["stdout"], result["stderr"], f"exit_{result['exit_code']}"),
        )
    parsed = _last_json_object(result["stdout"])
    if not parsed:
        return ProviderResult("claude", model, "", latency_seconds=latency, error="unparseable_cli_json")
    if parsed.get("is_error"):
        return ProviderResult("claude", model, "", latency_seconds=latency, error=_claude_cli_error(result["stdout"], result["stderr"], "claude_cli_error"))
    text = str(parsed.get("result") or "")
    usage = parsed.get("usage") or {}
    model_usage = parsed.get("modelUsage") or {}
    reported_models = sorted(model_usage.keys()) if isinstance(model_usage, dict) else []
    actual_model = parsed.get("model") or (reported_models[0] if reported_models else model)
    raw_usage = dict(usage) if isinstance(usage, dict) else {}
    raw_usage.update({
        "reported_models": reported_models,
        "num_turns": parsed.get("num_turns"),
        "duration_ms": parsed.get("duration_ms"),
        "permission_denials": len(parsed.get("permission_denials") or []),
        "session_id_present": bool(parsed.get("session_id")),
        "cwd_workspace_name": Path(workspace_dir).name,
    })
    return ProviderResult(
        "claude", str(actual_model), text,
        input_tokens=int(usage["input_tokens"]) if isinstance(usage.get("input_tokens"), int) else None,
        output_tokens=int(usage["output_tokens"]) if isinstance(usage.get("output_tokens"), int) else None,
        cost_usd=parsed.get("total_cost_usd"),
        latency_seconds=latency,
        raw_usage=raw_usage,
        error=None if text else "empty_result",
    )


def call_agy_workspace(
    prompt: str,
    *,
    workspace_dir: str | Path,
    model: str = "gemini-4-neon-high",
    timeout: float = 900,
    run_fn: Callable[..., subprocess.CompletedProcess] | None = None,
) -> ProviderResult:
    """Blind Gemini session through the official agy CLI in sandbox mode.

    Uses only the subscription-authenticated agy account; no Gemini API key,
    no process-env key, no paid quota fallback.
    """
    command = [
        "agy",
        "--sandbox",
        "-p", prompt,
        "--model", model,
        "--output-format", "json",
        "--print-timeout", f"{int(timeout)}s",
        "--disable-slash-commands",
    ]
    result = _run_cli(command, input_text=None, cwd=str(workspace_dir), timeout=timeout + 60, run_fn=run_fn)
    latency = result["elapsed"]
    if result.get("timed_out"):
        return ProviderResult("agy", model, "", latency_seconds=latency, error="timeout")
    if result["exit_code"] != 0:
        return ProviderResult(
            "agy", model, "",
            latency_seconds=latency,
            error=_sanitize(result["stderr"] or result["stdout"], 500) or f"exit_{result['exit_code']}",
        )
    parsed = _last_json_object(result["stdout"])
    if not parsed:
        return ProviderResult("agy", model, "", latency_seconds=latency, error="unparseable_cli_json")
    status = str(parsed.get("status") or "")
    if status and status.upper() != "SUCCESS":
        return ProviderResult("agy", model, "", latency_seconds=latency, error=f"agy_status:{status}")
    text = str(parsed.get("response") or "")
    usage = parsed.get("usage") or {}
    raw_usage = dict(usage) if isinstance(usage, dict) else {}
    raw_usage.update({
        "model_requested": model,
        "conversation_id_present": bool(parsed.get("conversation_id")),
        "duration_seconds": parsed.get("duration_seconds"),
        "num_turns": parsed.get("num_turns"),
        "sandbox": True,
        "cwd_workspace_name": Path(workspace_dir).name,
    })
    return ProviderResult(
        "agy", model, text,
        input_tokens=usage.get("input_tokens") if isinstance(usage.get("input_tokens"), int) else None,
        output_tokens=usage.get("output_tokens") if isinstance(usage.get("output_tokens"), int) else None,
        cost_usd=None,
        latency_seconds=latency,
        raw_usage=raw_usage,
        error=None if text else "empty_result",
    )


def call_codex(
    prompt: str,
    *,
    model: str = "gpt-6.1-terra",
    timeout: float = 600,
    run_fn: Callable[..., subprocess.CompletedProcess] | None = None,
    use_stdin: bool = True,
) -> ProviderResult:
    """Call Codex CLI read-only; long prompts go via stdin when possible."""
    tmp = tempfile.mkdtemp(prefix="docbenchtr_codex_")
    last_message = Path(tmp) / "last_message.txt"
    command = [
        "codex", "exec",
        "--ignore-user-config", "-m", model,
        "--skip-git-repo-check",
        "--ephemeral",
        "-s", "read-only",
        "--json",
        "--color", "never",
        "-o", str(last_message),
    ]
    if use_stdin:
        command.append("-")
    else:
        command.append(prompt)
    result = _run_cli(
        command,
        input_text=prompt if use_stdin else None,
        cwd=tmp,
        timeout=timeout,
        run_fn=run_fn,
    )
    latency = result["elapsed"]
    if result.get("timed_out"):
        return ProviderResult("codex", model, "", latency_seconds=latency, error="timeout")
    if result["exit_code"] != 0:
        return ProviderResult(
            "codex", model, "",
            latency_seconds=latency,
            error=_sanitize(result["stderr"] or result["stdout"], 500) or f"exit_{result['exit_code']}",
        )
    text = ""
    if last_message.exists():
        text = last_message.read_text(encoding="utf-8", errors="replace").strip()
    usage = None
    for line in result["stdout"].splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except Exception:
            continue
        if event.get("type") == "turn.completed":
            usage = event.get("usage")
        item = event.get("item") or {}
        if event.get("type") == "item.completed" and item.get("type") == "agent_message":
            text = str(item.get("text") or text or "")
    usage = usage if isinstance(usage, dict) else {}
    return ProviderResult(
        "codex", model, text,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        latency_seconds=latency,
        raw_usage=usage,
        error=None if text else "empty_result",
    )


def call_gemini(
    prompt: str,
    *,
    model: str = "gemini-3.5-flash-lite",
    env_file: str | Path | None = None,
    max_output_tokens: int = 4096,
    temperature: float = 0.0,
    client: GeminiClient | None = None,
) -> ProviderResult:
    """Call Gemini API using the key from gemini.env only (never process env)."""
    started = time.perf_counter()
    try:
        if client is None:
            key, _source = load_gemini_key(env_file, allow_process_env=False)
            client = GeminiClient(key, model=model)
        response = client.generate(
            prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
        )
    except Exception as error:
        return ProviderResult(
            "gemini", model, "",
            latency_seconds=time.perf_counter() - started,
            error=_sanitize(f"{type(error).__name__}: {error}", 500),
        )
    return ProviderResult(
        "gemini", response.model, response.text,
        input_tokens=response.prompt_tokens,
        output_tokens=response.output_tokens,
        latency_seconds=time.perf_counter() - started,
        raw_usage=response.raw_usage or {},
        error=None if response.text else "empty_result",
    )


def extract_json_payload(text: str) -> Any | None:
    """Parse JSON from model text; optional fenced code block is rejected."""
    stripped = (text or "").strip()
    if not stripped or stripped.startswith("```"):
        return None
    try:
        return json.loads(stripped)
    except Exception:
        return None
