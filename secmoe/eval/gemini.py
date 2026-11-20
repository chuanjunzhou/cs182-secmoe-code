"""Gemini as a judge backend, over the plain REST API (standard library only, no SDK).

Wire format, from Google's OpenAPI description of the Gemini API v1beta (read 2026-11-13, linked from
https://ai.google.dev/api/generate-content):

    POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
    x-goog-api-key: <key>                      (a header: the key never goes into the URL)
    {"systemInstruction": {"parts": [{"text": ...}]},
     "contents": [{"role": "user", "parts": [{"text": ...}]}],
     "generationConfig": {"temperature": 0, "seed": 0, "candidateCount": 1, "maxOutputTokens": N,
                          "thinkingConfig": {"thinkingLevel": "LOW"}}}

    reply: candidates[0].content.parts[].text (parts with "thought": true are the model's thoughts),
           candidates[0].finishReason, promptFeedback.blockReason (then there are no candidates),
           usageMetadata.{promptTokenCount, candidatesTokenCount, thoughtsTokenCount}

What matters for a one-word verdict:
  * Thought tokens are billed as output, and the docs say the output limit includes them, so the limit has to
    leave room for the thoughts: with too small a limit the reply is empty (finishReason MAX_TOKENS).
  * ``temperature`` is silently ignored on Gemini 3.6 Flash and newer. The seed is fixed instead, and the
    verdict cache makes a rerun return the same verdicts.
  * ``thinkingLevel`` (MINIMAL, LOW, MEDIUM, HIGH) is for Gemini 3 and later; MINIMAL is not offered by
    gemini-3.8-flash or the Gemini 4 models. Older models take ``thinkingBudget`` and reject ``thinkingLevel``.
  * The default safety settings are left alone. A blocked prompt or reply is recorded as ``<blocked:REASON>``,
    which parses to "unknown", and is counted in ``usage['blocked']``.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from secmoe.eval.judge import SYSTEM_PROMPT

DEFAULT_GEMINI_JUDGE = "gemini-3.8-flash"
API_BASE = "https://generativelanguage.googleapis.com"
API_VERSION = "v1beta"
THINKING_LEVELS = ("MINIMAL", "LOW", "MEDIUM", "HIGH")
MAX_OUTPUT_TOKENS = {"MINIMAL": 512, "LOW": 2048, "MEDIUM": 4096, "HIGH": 8192}  # thoughts plus the one-word answer
RETRYABLE = (408, 429, 500, 502, 503, 504)
BLOCKED_FINISH = ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION", "SPII")

# (url, headers, body, timeout seconds) -> (HTTP status, response headers, response body)
Transport = Callable[[str, dict, bytes, float], tuple]


class GeminiError(RuntimeError):
    pass


def gemini_backend_name(model: str, thinking_level: str | None = "LOW", thinking_budget: int | None = None) -> str:
    """The name the verdict cache files this backend under: verdicts from different thinking settings never mix."""
    if thinking_level:
        return f"gemini:{model}:think-{thinking_level.lower()}"
    if thinking_budget is not None:
        return f"gemini:{model}:budget-{thinking_budget}"
    return f"gemini:{model}"


def _urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:  # a reply with an error status still carries a JSON body worth reading
        return e.code, dict(e.headers or {}), e.read()


class GeminiJudge:
    """Gemini through generateContent; concurrent requests, retries with backoff on 429 / 5xx / dropped connections."""

    def __init__(self, model: str = DEFAULT_GEMINI_JUDGE, *, workers: int = 8, thinking_level: str | None = "LOW",
                 thinking_budget: int | None = None, max_output_tokens: int | None = None, seed: int = 0,
                 max_retries: int = 6, timeout: float = 180.0, max_backoff: float = 60.0, fatal_after: int = 3,
                 api_key: str | None = None, base_url: str = API_BASE, transport: Transport | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise GeminiError("no Gemini API key: put a line GEMINI_API_KEY=... in the project's .env file "
                              "(never on a command line or in chat)")
        level = thinking_level.upper() if thinking_level else None
        if level and level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level must be one of {THINKING_LEVELS} or None, not {thinking_level!r}")
        if level and thinking_budget is not None:
            raise ValueError("give thinking_level (Gemini 3 and later) or thinking_budget (older models), not both")
        self.model, self.thinking_level, self.thinking_budget, self.seed = model, level, thinking_budget, seed
        self.name = gemini_backend_name(model, level, thinking_budget)
        self.max_output_tokens = max_output_tokens or (
            MAX_OUTPUT_TOKENS[level] if level else thinking_budget + 512 if thinking_budget is not None else 4096)
        self.workers, self.max_retries, self.timeout, self.max_backoff = workers, max_retries, timeout, max_backoff
        self.fatal_after = fatal_after
        self.load_seconds = 0.0
        self.usage = {"calls": 0, "errors": 0, "retries": 0, "input_tokens": 0, "output_tokens": 0,
                      "thinking_tokens": 0, "blocked": 0, "empty": 0}
        self._key = key
        self._url = f"{base_url.rstrip('/')}/{API_VERSION}/models/{model}:generateContent"
        self._headers = {"Content-Type": "application/json", "x-goog-api-key": key}
        self._transport = transport or _urllib_transport
        self._sleep = sleep
        self._lock = threading.Lock()
        self._succeeded = False   # any HTTP 200 so far: the key, the model id and the request format are fine
        self._hard = 0            # non-retryable failures before the first success
        self._abort: str | None = None
        self._logged = 0

    # ------------------------------------------------------------------------------------ request / reply

    def body(self, prompt: str) -> dict[str, Any]:
        config: dict[str, Any] = {"temperature": 0.0, "seed": self.seed, "candidateCount": 1,
                                  "maxOutputTokens": self.max_output_tokens}
        if self.thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        elif self.thinking_budget is not None:
            config["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
        return {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": config}

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "<key>")

    def _log(self, msg: str) -> None:
        with self._lock:
            self._logged += 1
            n = self._logged
        if n <= 8:
            print(f"[gemini judge] {msg}" + (" (further messages suppressed)" if n == 8 else ""), flush=True)

    def _count(self, **deltas: int) -> None:
        with self._lock:
            for k, v in deltas.items():
                self.usage[k] += v

    def _error_detail(self, status: int, headers: dict, raw: bytes) -> tuple[str, float | None]:
        message, retry_after = "", None
        try:
            err = (json.loads(raw) or {}).get("error") or {}
            message = f"{err.get('status') or ''} {err.get('message') or ''}".strip()
            for d in err.get("details") or []:
                delay = d.get("retryDelay") if isinstance(d, dict) else None
                if isinstance(delay, str) and delay.endswith("s"):
                    retry_after = float(delay[:-1])
        except (ValueError, AttributeError, TypeError):
            message = raw[:200].decode("utf-8", "replace") if raw else ""
        header = next((v for k, v in (headers or {}).items() if k.lower() == "retry-after"), None)
        if retry_after is None and header:
            try:
                retry_after = float(header)
            except ValueError:
                pass
        return self._redact(f"HTTP {status}: {message[:300]}"), retry_after

    def _parse(self, raw: bytes) -> str | None:
        try:
            data = json.loads(raw)
        except ValueError:
            self._count(errors=1)
            self._log("a 200 reply that is not JSON")
            return None
        usage = data.get("usageMetadata") or {}
        thoughts = int(usage.get("thoughtsTokenCount") or 0)
        with self._lock:
            self._succeeded = True
            self.usage["calls"] += 1
            self.usage["input_tokens"] += int(usage.get("promptTokenCount") or 0)
            self.usage["output_tokens"] += int(usage.get("candidatesTokenCount") or 0) + thoughts
            self.usage["thinking_tokens"] += thoughts
        candidates = data.get("candidates") or []
        if not candidates:
            self._count(blocked=1)
            return f"<blocked:{(data.get('promptFeedback') or {}).get('blockReason') or 'NO_CANDIDATES'}>"
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text") or "" for p in parts if isinstance(p, dict) and not p.get("thought"))
        if text.strip():
            return text
        finish = candidates[0].get("finishReason") or "UNKNOWN"
        if finish in BLOCKED_FINISH:
            self._count(blocked=1)
            return f"<blocked:{finish}>"
        self._count(empty=1)
        self._log(f"empty reply, finishReason {finish}" + ("; raise max_output_tokens" if finish == "MAX_TOKENS" else ""))
        return None  # not a verdict and not cached: the next run asks again

    def _hard_failure(self, detail: str) -> None:
        with self._lock:
            self.usage["errors"] += 1
            if not self._succeeded:
                self._hard += 1
                if self._hard >= self.fatal_after and not self._abort:
                    self._abort = detail
        self._log(detail)

    def _one(self, prompt: str) -> str | None:
        body = json.dumps(self.body(prompt)).encode("utf-8")
        detail = "no attempt made"
        for attempt in range(self.max_retries + 1):
            if self._abort:
                return None
            retry_after = None
            try:
                status, headers, raw = self._transport(self._url, self._headers, body, self.timeout)
            except Exception as e:  # noqa: BLE001 - a dropped connection or a timeout: retry
                detail = self._redact(f"{type(e).__name__}: {e}")
            else:
                if status == 200:
                    return self._parse(raw)
                detail, retry_after = self._error_detail(status, headers, raw)
                if status not in RETRYABLE:
                    self._hard_failure(detail)
                    return None
            if attempt < self.max_retries:
                self._count(retries=1)
                self._sleep(min(self.max_backoff, retry_after if retry_after is not None else 2.0 ** attempt)
                            + random.uniform(0, 1))
        self._count(errors=1)
        self._log(f"gave up after {self.max_retries + 1} attempts: {detail}")
        return None

    def complete(self, prompts: list[str]) -> list[str | None]:
        if not prompts:
            return []
        if not self._abort:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                out = list(pool.map(self._one, prompts))
        if self._abort:
            raise GeminiError(f"the Gemini API rejected the first {self._hard} calls, so nothing more was sent: {self._abort}")
        return out
