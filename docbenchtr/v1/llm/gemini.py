"""Safe Gemini API helper for question generation / annotation / judging.

The key is read from the local ``gemini.env`` file by default and is never
printed, logged, returned, or written into report payloads.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_ENV_FILE = Path.home() / ".docbenchtr" / "gemini.env"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
_SECRET_PATTERNS = (re.compile(r"AIza[0-9A-Za-z_\-]{16,}"),)


def redact_secrets(text: str, extra_secret: str | None = None) -> str:
    value = str(text or "")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[REDACTED]", value)
    if extra_secret:
        value = value.replace(extra_secret, "[REDACTED]")
    return value


def parse_env_file(path: str | Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        values[key.strip()] = value
    return values


def load_gemini_key(
    env_file: str | Path | None = None,
    *,
    allow_process_env: bool = False,
) -> tuple[str, str]:
    """Return ``(key, source)``; never expose the key in errors/logs.

    Priority: explicit/file ``gemini.env`` (the canonical local file named by
    the project owner), optionally the process environment for Colab Secrets.
    """
    path = Path(env_file or os.environ.get("DOCBENCHTR_GEMINI_ENV", DEFAULT_ENV_FILE))
    if path.exists():
        values = parse_env_file(path)
        key = values.get("GEMINI_API_KEY", "").strip()
        if key:
            return key, f"file:{path.name}"
    if allow_process_env:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if key:
            return key, "process_env"
    raise RuntimeError(
        "GEMINI_API_KEY not found in the configured env file; no secret value was logged"
    )


@dataclass
class GeminiResponse:
    text: str
    prompt_tokens: int | None
    output_tokens: int | None
    model: str
    finish_reason: str | None = None
    raw_usage: dict[str, Any] | None = None


class GeminiClient:
    """Minimal JSON-safe Gemini generateContent client."""

    def __init__(
        self,
        key: str,
        *,
        model: str = DEFAULT_MODEL,
        timeout: int = 120,
        post_fn: Callable[[str, Mapping[str, str], Mapping[str, Any], int], Mapping[str, Any]] | None = None,
    ) -> None:
        if not key:
            raise ValueError("Gemini key is required")
        self._key = key
        self.model = model
        self.timeout = timeout
        self._post_fn = post_fn
        self.request_log: list[dict[str, Any]] = []

    def _http_post(self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: int) -> Mapping[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        response_mime_type: str | None = None,
    ) -> GeminiResponse:
        url = f"{API_ROOT}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._key,
        }
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if response_mime_type:
            payload["generationConfig"]["responseMimeType"] = response_mime_type
        started = time.perf_counter()
        try:
            post = self._post_fn or self._http_post
            data = post(url, headers, payload, self.timeout)
        except urllib.error.HTTPError as error:
            body = ""
            try:
                body = error.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(
                f"Gemini HTTP {error.code}: {redact_secrets(body, self._key)}"
            ) from None
        except Exception as error:
            raise RuntimeError(
                f"Gemini request failed: {type(error).__name__}: {redact_secrets(str(error), self._key)}"
            ) from None
        candidates = data.get("candidates") or []
        text = ""
        finish_reason = None
        if candidates:
            finish_reason = candidates[0].get("finishReason")
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "".join(str(part.get("text", "")) for part in parts)
        usage = data.get("usageMetadata") or {}
        self.request_log.append({
            "model": self.model,
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "prompt_tokens": usage.get("promptTokenCount"),
            "output_tokens": usage.get("candidatesTokenCount"),
            "status": "ok",
        })
        return GeminiResponse(
            text=text,
            prompt_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
            model=self.model,
            finish_reason=finish_reason,
            raw_usage=dict(usage),
        )
