"""Task 1 demonstrations verifying llm_client.py status handling, truncation, memory, and 429 retries."""

from __future__ import annotations

from typing import Any

from llm_client import LLMClientError, call_llm, get_client_stats, reset_client_stats
import mock_llm


def run_llm_client_demos() -> dict[str, Any]:
    """Execute and capture the four required llm_client demonstrations (a)-(d)."""
    # (a) Missing Authorization header -> 401; wrong URL -> 404
    mock_llm.reset()
    reset_client_stats()
    status_401 = None
    try:
        call_llm(
            [{"role": "user", "content": "Hello"}],
            headers={"Content-Type": "application/json"},
        )
    except LLMClientError as exc:
        status_401 = exc.status_code

    mock_llm.reset()
    reset_client_stats()
    status_404 = None
    try:
        call_llm(
            [{"role": "user", "content": "Hello"}],
            url="https://openrouter.ai/api/v1/wrong-endpoint",
        )
    except LLMClientError as exc:
        status_404 = exc.status_code

    # (b) max_tokens=3 returns finish_reason="length"
    mock_llm.reset()
    reset_client_stats()
    trunc_text, trunc_meta = call_llm(
        [{"role": "user", "content": "Tell me about Tata Play."}],
        max_tokens=3,
        return_metadata=True,
    )

    # (c) Statelessness / conversation memory
    mock_llm.reset()
    reset_client_stats()
    reply_no_history = call_llm([{"role": "user", "content": "What is my name?"}])
    reply_with_history = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Hello Asha, how can I help you?"},
            {"role": "user", "content": "What is my name?"},
        ]
    )

    # (d) 30 simple calls after reset -> 3 rate limits recovered, 33 total post calls
    mock_llm.reset()
    reset_client_stats()
    replies_30 = [
        call_llm([{"role": "user", "content": f"Ping {idx}"}])
        for idx in range(30)
    ]
    loop_stats = get_client_stats()

    return {
        "demo_a_401_status": status_401,
        "demo_a_404_status": status_404,
        "demo_b_max_tokens_3": {
            "text": trunc_text,
            "finish_reason": trunc_meta["finish_reason"],
        },
        "demo_c_stateless_vs_history": {
            "without_history": reply_no_history,
            "with_history": reply_with_history,
        },
        "demo_d_30_calls_retry": {
            "successful_responses": len(replies_30),
            "recovered_rate_limits": loop_stats["recovered_rate_limits"],
            "total_post_calls": loop_stats["total_calls"],
        },
    }
