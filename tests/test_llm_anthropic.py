"""Anthropic 스트리밍 어댑터. 가짜 클라이언트로 API 키 없이 돈다."""

from __future__ import annotations

import asyncio

from llm.anthropic import AnthropicEngine
from llm.common import user_prompt
from tests.llm_fakes import (
    ConnectionErr,
    RateLimitErr,
    anthropic_client,
    anthropic_message,
    anthropic_text,
)

ARGS = dict(static_system="[persona]", dynamic_context="[ctx]", user_utterance="안녕")


def run(engine, **overrides):
    return asyncio.run(engine.generate(**{**ARGS, **overrides}))


def test_success_records_text_tokens_ttft():
    client = anthropic_client([anthropic_text("안녕"), anthropic_text("!")], anthropic_message())
    r = run(AnthropicEngine("c1", client=client))
    assert r.text == "안녕!"
    assert r.input_tokens == 50
    assert r.output_tokens == 5
    assert r.raw["cached_tokens"] == 10
    assert r.raw["reasoning_tokens"] == 0
    assert r.raw["ttft_ms"] is not None
    assert r.raw["latency_ms"] >= r.raw["ttft_ms"]
    assert r.raw["finish_reason"] == "end_turn"
    assert r.raw["resolved_model"] == "c1-2026-01-01"
    assert r.model == "c1"
    assert r.error is None
    assert r.blocked_by_vendor is False


def test_request_shape():
    client = anthropic_client([], anthropic_message())
    run(AnthropicEngine("c1", client=client))
    kw = client.messages.calls[0]
    assert kw["model"] == "c1"
    assert kw["system"] == "[persona]"
    assert kw["max_tokens"] == 200
    assert kw["messages"] == [{"role": "user", "content": user_prompt("[ctx]", "안녕")}]
    assert "temperature" not in kw
    # 사고가 기본으로 켜진 모델(claude-haiku-5-5 등)은 200 토큰을 사고에 다 써서 빈 답이 된다.
    assert kw["thinking"] == {"type": "disabled"}


def test_refusal_is_vendor_block():
    client = anthropic_client([], anthropic_message("", stop_reason="refusal"))
    r = run(AnthropicEngine("c1", client=client))
    assert r.blocked_by_vendor is True
    assert r.raw["finish_reason"] == "refusal"


def test_max_tokens_empty_not_blocked():
    client = anthropic_client([], anthropic_message("", stop_reason="max_tokens"))
    r = run(AnthropicEngine("c1", client=client))
    assert r.text == ""
    assert r.blocked_by_vendor is False
    assert r.raw["ttft_ms"] is None
    assert r.error is None


def test_cache_read_none_is_zero():
    client = anthropic_client([], anthropic_message(cache_read=None))
    r = run(AnthropicEngine("c1", client=client))
    assert r.raw["cached_tokens"] == 0


def test_stream_drop_after_first_token():
    client = anthropic_client(
        [anthropic_text("안녕")], anthropic_message(), fail_at=1, exc=ConnectionErr()
    )
    r = run(AnthropicEngine("c1", client=client))
    assert r.text == ""
    assert r.error == "connection"
    assert r.raw["error_detail"] == {"type": "ConnectionErr", "status_code": None}


def test_rate_limit_absorbed():
    client = anthropic_client([], anthropic_message(), enter_exc=RateLimitErr())
    r = run(AnthropicEngine("c1", client=client))
    assert r.error == "rate_limit"
    assert r.text == ""


def test_thinking_ignored():
    client = anthropic_client([], anthropic_message())
    r = run(AnthropicEngine("c1", client=client), thinking=True)
    assert r.raw["thinking_ignored"] is True


def test_settings():
    e = AnthropicEngine("c1", timeout_s=10, max_retries=0, client=object())
    assert e.settings == {
        "provider": "anthropic",
        "thinking": "disabled",
        "timeout_s": 10,
        "max_retries": 0,
    }


def test_clean_eof_without_stop_is_stream_error():
    # SDK 는 message_stop 없이 끝나도 예외 없이 그때까지의 스냅샷을 돌려준다.
    client = anthropic_client([anthropic_text("안녕 ")], anthropic_message("안녕 ", stop_reason=None))
    r = run(AnthropicEngine("c1", client=client))
    assert r.text == ""
    assert r.error == "stream"
    assert r.raw["error_detail"] == {"type": "stream", "status_code": None}


def test_thinking_tokens_recorded_as_reasoning():
    client = anthropic_client([], anthropic_message("", stop_reason="max_tokens", thinking_tokens=200))
    r = run(AnthropicEngine("c1", client=client))
    assert r.raw["reasoning_tokens"] == 200
