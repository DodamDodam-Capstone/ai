"""LLM 답 토큰 상한은 한 곳(core.interfaces.MAX_OUTPUT_TOKENS)에서 정하고 운영·평가가 함께 따른다.

200 에서는 SCRUM-219 최종 평가 답 254개 중 3개가 문장 중간에서 잘렸다. 400 으로 올렸다.
"""

from __future__ import annotations

import inspect

import pytest

from core.interfaces import MAX_OUTPUT_TOKENS, LLMEngine


def test_cap_is_400():
    assert MAX_OUTPUT_TOKENS == 400


def _default(cls):
    return inspect.signature(cls.generate).parameters["max_output_tokens"].default


def test_interface_default_uses_cap():
    assert _default(LLMEngine) == MAX_OUTPUT_TOKENS


@pytest.mark.parametrize(
    "module, cls",
    [("llm.anthropic", "AnthropicEngine"), ("llm.openai", "OpenAIEngine"), ("llm.gemini", "GeminiEngine")],
)
def test_adapter_default_uses_cap(module, cls):
    engine = getattr(__import__(module, fromlist=[cls]), cls)
    assert _default(engine) == MAX_OUTPUT_TOKENS


def test_eval_runner_uses_cap():
    from llm_eval import runner

    assert runner.MAX_OUTPUT_TOKENS == MAX_OUTPUT_TOKENS
