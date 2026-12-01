"""Resilient chat-completion client wrapping mock_llm.py with configurable live mode."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import requests

import mock_llm


logger = logging.getLogger(__name__)

DEFAULT_MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

_client_stats: dict[str, int] = {
    "total_calls": 0,
    "recovered_rate_limits": 0,
    "length_truncations": 0,
}


class LLMClientError(RuntimeError):
    """Raised when the chat-completion endpoint returns a non-retryable or exhausted error."""

    def __init__(self, status_code: int, message: str) -> None:
        """Initialize error with HTTP status code and descriptive message."""
        self.status_code = status_code
        super().__init__(f"LLM API error (status={status_code}): {message}")


def reset_client_stats() -> None:
    """Reset client request and rate-limit recovery counters."""
    _client_stats["total_calls"] = 0
    _client_stats["recovered_rate_limits"] = 0
    _client_stats["length_truncations"] = 0


def get_client_stats() -> dict[str, int]:
    """Return a copy of client call, rate-limit recovery, and truncation counts."""
    return dict(_client_stats)


def _is_live_mode() -> bool:
    """Return True when LLM_MODE=live is configured in the environment."""
    return os.environ.get("LLM_MODE", "").strip().lower() == "live"


def _build_headers(live_mode: bool) -> dict[str, str]:
    """Construct Authorization and Content-Type request headers without embedding secrets."""
    if live_mode:
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("LLM_API_KEY") or ""
        if not api_key.strip():
            raise LLMClientError(
                401,
                "LLM_MODE=live requires OPENROUTER_API_KEY or LLM_API_KEY environment variable.",
            )
        token = api_key.strip()
    else:
        token = "offline-mock-token"
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _extract_error_message(response: Any) -> str:
    """Extract a readable error string from an HTTP or mock response."""
    try:
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            return str(data["error"].get("message", data))
        return str(data)
    except Exception:
        return str(getattr(response, "text", "Unknown error"))


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
    *,
    url: str | None = None,
    headers: dict[str, str] | None = None,
    return_metadata: bool = False,
) -> str | tuple[str, dict[str, Any]]:
    """Call mock_llm.post (or requests.post when LLM_MODE=live) with exponential backoff on HTTP 429."""
    live_mode = _is_live_mode()
    target_url = url if url is not None else (LIVE_URL if live_mode else mock_llm.URL)
    req_headers = headers if headers is not None else _build_headers(live_mode)
    payload: dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    post_fn = requests.post if live_mode else mock_llm.post

    rate_limit_retries = 0
    for attempt in range(MAX_RETRIES + 1):
        _client_stats["total_calls"] += 1
        response = post_fn(target_url, headers=req_headers, json=payload, timeout=30)
        status = int(response.status_code)

        if status == 200:
            body = response.json()
            choice = body["choices"][0]
            content = str(choice["message"]["content"])
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                _client_stats["length_truncations"] += 1
                logger.warning("LLM response truncated with finish_reason='length' (max_tokens=%s).", max_tokens)
            if return_metadata:
                return content, {
                    "status_code": status,
                    "finish_reason": finish_reason,
                    "retries": rate_limit_retries,
                    "usage": body.get("usage", {}),
                }
            return content

        if status == 429:
            if attempt < MAX_RETRIES:
                _client_stats["recovered_rate_limits"] += 1
                rate_limit_retries += 1
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue
            raise LLMClientError(429, "Rate limit exceeded after maximum retries.")

        # Non-retryable client/server errors (400, 401, 404, etc.)
        raise LLMClientError(status, _extract_error_message(response))

    raise LLMClientError(429, "Exhausted retry loop unexpectedly.")
