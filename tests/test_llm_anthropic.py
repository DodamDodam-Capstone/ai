"""Anthropic 스트리밍 어댑터. 가짜 클라이언트로 API 키 없이 돈다."""

from __future__ import annotations

import asyncio

import pytest

from core.interfaces import MAX_OUTPUT_TOKENS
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
    assert kw["max_tokens"] == MAX_OUTPUT_TOKENS
    assert kw["messages"] == [{"role": "user", "content": user_prompt("[ctx]", "안녕")}]
    assert "temperature" not in kw
    # 사고가 기본으로 켜진 모델(claude-haiku-5-5 등)은 답 상한을 사고에 다 써서 빈 답이 된다.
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
        "effort": None,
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


# ------------------------------------------------------- SCRUM-215 사고·effort


def test_default_request_sends_no_effort():
    client = anthropic_client([], anthropic_message())
    run(AnthropicEngine("c1", client=client))
    kw = client.messages.calls[0]
    assert kw["thinking"] == {"type": "disabled"}
    assert "output_config" not in kw
    assert kw["max_tokens"] == MAX_OUTPUT_TOKENS


def test_disabled_with_effort_high():
    client = anthropic_client([], anthropic_message())
    run(AnthropicEngine("c1", client=client, effort="high"))
    kw = client.messages.calls[0]
    assert kw["thinking"] == {"type": "disabled"}
    assert kw["output_config"] == {"effort": "high"}
    assert kw["max_tokens"] == MAX_OUTPUT_TOKENS


def test_adaptive_adds_allowance_to_max_tokens():
    client = anthropic_client([], anthropic_message())
    engine = AnthropicEngine(
        "c1", client=client, thinking="adaptive", effort="low", thinking_allowance=800
    )
    run(engine)
    kw = client.messages.calls[0]
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "low"}
    assert kw["max_tokens"] == MAX_OUTPUT_TOKENS + 800


def test_thinking_block_not_in_text():
    client = anthropic_client(
        [anthropic_text("안녕!")], anthropic_message("안녕!", thinking_block="생각")
    )
    r = run(AnthropicEngine("c1", client=client, thinking="adaptive"))
    assert r.text == "안녕!"


def test_adaptive_thinking_only_reply_is_empty():
    # 사고가 여유분까지 다 쓰면 텍스트 없이 max_tokens 로 끝난다. 실행기가 empty_reply 로 표시한다.
    client = anthropic_client(
        [], anthropic_message("", stop_reason="max_tokens", thinking_block="생각")
    )
    r = run(AnthropicEngine("c1", client=client, thinking="adaptive"))
    assert r.text == ""
    assert r.error is None
    assert r.raw["finish_reason"] == "max_tokens"


def test_settings_record_thinking_and_effort():
    e = AnthropicEngine(
        "c1", client=object(), thinking="adaptive", effort="medium", thinking_allowance=500
    )
    assert e.settings["thinking"] == "adaptive"
    assert e.settings["effort"] == "medium"
    assert e.settings["thinking_allowance"] == 500
    d = AnthropicEngine("c1", client=object())
    assert d.settings["thinking"] == "disabled"
    assert d.settings["effort"] is None
    assert "thinking_allowance" not in d.settings


@pytest.mark.parametrize(
    "kw", [{"thinking": "enabled"}, {"effort": "huge"}, {"thinking_allowance": -1}]
)
def test_invalid_settings_raise(kw):
    with pytest.raises(ValueError):
        AnthropicEngine("c1", client=object(), **kw)


# ------------------------------------------------------- SCRUM-153 프롬프트 캐싱


def test_prompt_cache_marks_only_persona():
    client = anthropic_client([], anthropic_message())
    run(AnthropicEngine("c1", client=client, prompt_cache=True))
    kw = client.messages.calls[0]
    assert kw["system"] == [
        {"type": "text", "text": "[persona]", "cache_control": {"type": "ephemeral"}}
    ]
    # 아이 정보와 발화에는 표시를 붙이지 않는다.
    assert kw["messages"] == [{"role": "user", "content": user_prompt("[ctx]", "안녕")}]


def test_prompt_cache_reports_total_input_tokens():
    message = anthropic_message(input_tokens=50, cache_read=1000)
    message.usage.cache_creation_input_tokens = 30
    r = run(
        AnthropicEngine("c1", client=anthropic_client([], message), prompt_cache=True)
    )
    assert r.input_tokens == 1080
    assert r.raw["cached_tokens"] == 1000
    assert r.raw["cache_write_tokens"] == 30


def test_prompt_cache_setting_is_recorded_only_when_on():
    assert AnthropicEngine("c1", client=object(), prompt_cache=True).settings[
        "prompt_cache"
    ]
    assert "prompt_cache" not in AnthropicEngine("c1", client=object()).settings


@pytest.mark.parametrize(
    "value,expected", [(None, False), ("", False), ("0", False), ("1", True)]
)
def test_prompt_cache_env(monkeypatch, value, expected):
    from llm.factory import build_llm

    if value is None:
        monkeypatch.delenv("ANTHROPIC_PROMPT_CACHE", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_PROMPT_CACHE", value)
    assert build_llm("anthropic", "c1", client=object()).prompt_cache is expected
