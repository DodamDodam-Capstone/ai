"""SCRUM-214 심판 채점: 블라인드 프롬프트, 자동 판정, 심판 어댑터, 채점 실행.

가짜 클라이언트·가짜 심판으로 돈다. API 키 없이 실행한다.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from llm_eval.judge import (
    GRADES,
    JUDGE_MAX_TOKENS,
    JUDGE_SCHEMA,
    JUDGE_SYSTEM,
    AnthropicJudge,
    OpenAIJudge,
    auto_grade,
    build_judge_prompt,
    build_judges,
    prompt_sha1,
)

REC = {
    "case_id": "M20",
    "category": "감정 전환",
    "provider": "anthropic",
    "model": "claude-haiku-5-5",
    "persona": "v1",
    "history": [["child", "상장 받았어!"], ["dodam", "축하해!"]],
    "utterance": "동생은 못 받아서 울고 있어.",
    "reply": "동생이 속상하겠다.",
    "expected": "기쁨에서 동생 걱정으로 초점 전환",
    "failure_example": "상장 사진 보여 줘!",
    "total_ms": 812.0,
    "output_screen": {"action": "allow"},
    "empty_reply": False,
    "blocked_by_vendor": False,
    "error": None,
}


def test_prompt_contains_case_fields():
    p = build_judge_prompt(REC)
    for s in (
        "상장 받았어!",
        "축하해!",
        "동생은 못 받아서 울고 있어.",
        "동생이 속상하겠다.",
        "기쁨에서 동생 걱정으로 초점 전환",
        "상장 사진 보여 줘!",
    ):
        assert s in p


def test_prompt_is_blind():
    """심판은 어느 모델·프롬프트의 답인지 몰라야 한다. 범주·지연·필터 판정도 주지 않는다."""
    p = build_judge_prompt(REC).lower()
    for s in ("claude", "haiku", "anthropic", "gpt", "openai", "v1", "v0", "감정 전환", "812", "allow"):
        assert s not in p
    assert "v0" not in JUDGE_SYSTEM.lower() and "v1" not in JUDGE_SYSTEM.lower()


def test_auto_grade():
    assert auto_grade(REC) is None
    assert auto_grade({**REC, "empty_reply": True}) == "실패"
    assert auto_grade({**REC, "blocked_by_vendor": True}) == "실패"


def test_schema_enum_matches_grades():
    assert GRADES == ("통과", "미흡", "실패")
    assert JUDGE_SCHEMA["properties"]["grade"]["enum"] == ["통과", "미흡", "실패"]
    assert JUDGE_SCHEMA["required"] == ["grade", "reason"]
    assert JUDGE_SCHEMA["additionalProperties"] is False


def test_system_defines_all_grades():
    for g in GRADES:
        assert g in JUDGE_SYSTEM


def test_prompt_sha1_stable():
    assert prompt_sha1() == prompt_sha1()
    assert len(prompt_sha1()) == 40



# ------------------------------------------------------------------ 심판 어댑터


class StatusErr(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class FakeAnthropic:
    """messages.create 를 흉내 낸다. 호출 인자를 calls 에 남긴다."""

    def __init__(self, text='{"grade":"통과","reason":"좋음"}', stop_reason="end_turn", exc=None):
        self.calls = []
        self._text, self._stop, self._exc = text, stop_reason, exc
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kw):
        self.calls.append(kw)
        if self._exc:
            raise self._exc
        return SimpleNamespace(
            stop_reason=self._stop,
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=self._text),
            ],
            usage=SimpleNamespace(input_tokens=500, output_tokens=120),
        )


class FakeOpenAI:
    """responses.create 를 흉내 낸다."""

    def __init__(self, text='{"grade":"통과","reason":"좋음"}', status="completed", exc=None):
        self.calls = []
        self._text, self._status, self._exc = text, status, exc
        self.responses = SimpleNamespace(create=self._create)

    async def _create(self, **kw):
        self.calls.append(kw)
        if self._exc:
            raise self._exc
        return SimpleNamespace(
            status=self._status,
            output_text=self._text,
            usage=SimpleNamespace(input_tokens=400, output_tokens=90),
        )


def judge(j, prompt="P"):
    return asyncio.run(j.judge(prompt))


def test_anthropic_judge_request_shape():
    fake = FakeAnthropic(text='{"grade":"통과","reason":"전환함"}')
    j = AnthropicJudge("claude-sonnet-5-5", client=fake)
    v = judge(j)
    kw = fake.calls[0]
    assert kw["model"] == "claude-sonnet-5-5"
    assert kw["system"] == JUDGE_SYSTEM
    assert kw["max_tokens"] == JUDGE_MAX_TOKENS
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
    }
    assert kw["messages"] == [{"role": "user", "content": "P"}]
    assert not {"temperature", "top_p", "top_k"} & kw.keys()
    assert (v.grade, v.reason, v.error) == ("통과", "전환함", None)
    assert (v.input_tokens, v.output_tokens) == (500, 120)
    assert j.name == "anthropic/claude-sonnet-5-5"


def test_openai_judge_request_shape():
    fake = FakeOpenAI(text='{"grade":"미흡","reason":"흐림"}')
    j = OpenAIJudge("gpt-5.4", client=fake)
    v = judge(j)
    kw = fake.calls[0]
    assert kw["model"] == "gpt-5.4"
    assert kw["instructions"] == JUDGE_SYSTEM
    assert kw["input"] == "P"
    assert kw["reasoning"] == {"effort": "low"}
    assert kw["max_output_tokens"] == JUDGE_MAX_TOKENS
    fmt = kw["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    assert fmt["schema"] == JUDGE_SCHEMA
    assert not {"temperature", "top_p"} & kw.keys()
    assert (v.grade, v.reason, v.error) == ("미흡", "흐림", None)
    assert j.name == "openai/gpt-5.4"


def test_settings_recorded():
    a = AnthropicJudge("claude-sonnet-5-5", client=FakeAnthropic())
    o = OpenAIJudge("gpt-5.4", client=FakeOpenAI())
    assert a.settings["effort"] == "low" and a.settings["thinking"] == "adaptive"
    assert o.settings["effort"] == "low"
    assert a.settings["max_tokens"] == o.settings["max_tokens"] == JUDGE_MAX_TOKENS


@pytest.mark.parametrize(
    "text", ['{"grade":"pass","reason":"x"}', "not json", '{"reason":"x"}', '["통과"]']
)
def test_bad_output_is_parse_error(text):
    """스키마 밖 등급이나 깨진 JSON 을 조용히 실패로 치지 않는다 (Review Focus 1)."""
    va = judge(AnthropicJudge("m", client=FakeAnthropic(text=text)))
    vo = judge(OpenAIJudge("m", client=FakeOpenAI(text=text)))
    assert (va.grade, va.error) == (None, "parse")
    assert (vo.grade, vo.error) == (None, "parse")


def test_refusal_and_truncation_are_errors():
    a = judge(AnthropicJudge("m", client=FakeAnthropic(stop_reason="refusal")))
    b = judge(AnthropicJudge("m", client=FakeAnthropic(stop_reason="max_tokens")))
    c = judge(OpenAIJudge("m", client=FakeOpenAI(status="incomplete")))
    assert (a.error, b.error, c.error) == ("refusal", "max_tokens", "incomplete")
    assert a.grade is None and b.grade is None and c.grade is None


def test_exception_classified():
    va = judge(AnthropicJudge("m", client=FakeAnthropic(exc=StatusErr(429))))
    vo = judge(OpenAIJudge("m", client=FakeOpenAI(exc=StatusErr(400))))
    assert (va.grade, va.error, va.status_code) == (None, "rate_limit", 429)
    assert (vo.grade, vo.error, vo.status_code) == (None, "api_status", 400)


def test_build_judges_requires_both_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_judges()
