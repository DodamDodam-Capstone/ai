"""OpenAI 스트리밍 어댑터. 가짜 클라이언트로 API 키 없이 돈다."""

from __future__ import annotations

import asyncio

from core.interfaces import MAX_OUTPUT_TOKENS
from llm.common import user_prompt
from llm.openai import OpenAIEngine
from tests.llm_fakes import (
    ConnectionErr,
    RateLimitErr,
    openai_client,
    openai_delta,
    openai_response,
    openai_terminal,
)

ARGS = dict(static_system="[persona]", dynamic_context="[ctx]", user_utterance="안녕")


def run(engine, **overrides):
    return asyncio.run(engine.generate(**{**ARGS, **overrides}))


def test_success_records_text_tokens_ttft():
    client = openai_client(
        [openai_delta("안녕"), openai_delta("!"), openai_terminal(openai_response())]
    )
    r = run(OpenAIEngine("m1", client=client))
    assert r.text == "안녕!"
    assert r.input_tokens == 50
    assert r.output_tokens == 5
    assert r.raw["cached_tokens"] == 10
    assert r.raw["reasoning_tokens"] == 0
    assert r.raw["ttft_ms"] is not None
    assert r.raw["latency_ms"] >= r.raw["ttft_ms"]
    assert r.raw["finish_reason"] == "completed"
    assert r.raw["resolved_model"] == "m1-2026-01-01"
    assert r.model == "m1"
    assert r.error is None
    assert r.blocked_by_vendor is False


def test_request_has_no_sampling_and_store_false():
    client = openai_client([openai_terminal(openai_response())])
    run(OpenAIEngine("m1", client=client))
    kw = client.responses.calls[0]
    assert kw["store"] is False
    assert "temperature" not in kw
    assert "reasoning" not in kw
    assert kw["model"] == "m1"
    assert kw["instructions"] == "[persona]"
    assert kw["input"] == user_prompt("[ctx]", "안녕")
    assert kw["max_output_tokens"] == MAX_OUTPUT_TOKENS


def test_reasoning_effort_passed():
    client = openai_client([openai_terminal(openai_response())])
    run(OpenAIEngine("m1", reasoning_effort="minimal", client=client))
    assert client.responses.calls[0]["reasoning"] == {"effort": "minimal"}


def test_incomplete_max_tokens_is_empty_not_blocked():
    resp = openai_response("", status="incomplete", reason="max_output_tokens")
    client = openai_client([openai_terminal(resp, "incomplete")])
    r = run(OpenAIEngine("m1", client=client))
    assert r.text == ""
    assert r.blocked_by_vendor is False
    assert r.raw["finish_reason"] == "incomplete:max_output_tokens"
    assert r.raw["ttft_ms"] is None
    assert r.error is None


def test_content_filter_is_vendor_block():
    resp = openai_response("", status="incomplete", reason="content_filter")
    r = run(OpenAIEngine("m1", client=openai_client([openai_terminal(resp, "incomplete")])))
    assert r.blocked_by_vendor is True


def test_refusal_item_is_vendor_block():
    resp = openai_response("", refusal=True)
    r = run(OpenAIEngine("m1", client=openai_client([openai_terminal(resp)])))
    assert r.blocked_by_vendor is True


def test_stream_drop_after_first_token():
    client = openai_client([openai_delta("안녕")], fail_at=1, exc=ConnectionErr())
    r = run(OpenAIEngine("m1", client=client))
    assert r.text == ""
    assert r.error == "connection"
    assert r.raw["error_detail"] == {"type": "ConnectionErr", "status_code": None}


def test_rate_limit_absorbed():
    client = openai_client([], enter_exc=RateLimitErr())
    r = run(OpenAIEngine("m1", client=client))
    assert r.error == "rate_limit"
    assert r.text == ""


def test_no_terminal_event():
    r = run(OpenAIEngine("m1", client=openai_client([openai_delta("안녕")])))
    assert r.error == "stream"
    assert r.text == ""
    assert r.raw["error_detail"] == {"type": "stream", "status_code": None}


def test_error_event_is_stream_error():
    from types import SimpleNamespace

    ev = SimpleNamespace(type="error", code="server_error", message="x")
    r = run(OpenAIEngine("m1", client=openai_client([ev])))
    assert r.error == "stream"


def test_failed_response_is_stream_error():
    resp = openai_response("", status="failed")
    r = run(OpenAIEngine("m1", client=openai_client([openai_terminal(resp, "failed")])))
    assert r.error == "stream"
    assert r.text == ""


def test_thinking_ignored():
    client = openai_client([openai_terminal(openai_response())])
    r = run(OpenAIEngine("m1", client=client), thinking=True)
    assert r.raw["thinking_ignored"] is True


def test_settings():
    e = OpenAIEngine("m1", reasoning_effort="low", timeout_s=10, max_retries=0, client=object())
    assert e.settings == {
        "provider": "openai",
        "reasoning_effort": "low",
        "timeout_s": 10,
        "max_retries": 0,
    }


def test_stream_read_to_end_after_terminal():
    # 종료 이벤트에서 break 하면 본문이 덜 읽힌 채 닫혀 HTTP/1.1 연결이 재사용되지 않는다.
    # 사례마다 새 연결 비용이 지연에 섞여 공급사 비교가 기운다.
    from types import SimpleNamespace

    trailing = SimpleNamespace(type="response.output_text.done")
    client = openai_client([openai_terminal(openai_response()), trailing])
    r = run(OpenAIEngine("m1", client=client))
    assert r.text == "안녕!"
    assert client.responses._stream.exhausted is True
