"""환경변수 기반 LLM 공급사 선택. API 키 없이 (더미 키 또는 주입 클라이언트로) 돈다."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from llm.anthropic import AnthropicEngine
from llm.factory import DEFAULT_MODEL, DEFAULT_PROVIDER, PROVIDERS, build_llm
from llm.openai import OpenAIEngine
from tests.llm_fakes import (
    anthropic_client,
    anthropic_message,
    anthropic_text,
    openai_client,
    openai_delta,
    openai_response,
    openai_terminal,
)

_ENV = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_REASONING_EFFORT",
    "ANTHROPIC_THINKING",
    "ANTHROPIC_EFFORT",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)


def test_providers():
    assert PROVIDERS == ("openai", "anthropic", "gemini")


def test_selects_openai_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "m1")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    e = build_llm()
    assert isinstance(e, OpenAIEngine)
    assert e.model == "m1"


def test_selects_anthropic_from_args(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "m1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    e = build_llm("anthropic", "c1")
    assert isinstance(e, AnthropicEngine)
    assert e.model == "c1"


def test_empty_model_env_is_missing(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with pytest.raises(ValueError, match="LLM_MODEL"):
        build_llm("openai")


def test_missing_model_raises(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with pytest.raises(ValueError, match="LLM_MODEL"):
        build_llm("openai")


def test_missing_key_raises_before_run():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_llm("openai", "m1")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        build_llm("anthropic", "c1")


def test_injected_client_skips_key_check():
    e = build_llm("openai", "m1", client=object())
    assert isinstance(e, OpenAIEngine)


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="mistral"):
        build_llm("mistral", "x")


def test_reasoning_effort_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "minimal")
    e = build_llm("openai", "m1", client=object())
    assert e.settings["reasoning_effort"] == "minimal"


def test_reasoning_effort_arg_wins(monkeypatch):
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "minimal")
    e = build_llm("openai", "m1", client=object(), reasoning_effort="low")
    assert e.settings["reasoning_effort"] == "low"


def test_kwargs_passed_to_adapter():
    e = build_llm("anthropic", "c1", client=object(), max_retries=0, timeout_s=5)
    assert e.settings["max_retries"] == 0
    assert e.settings["timeout_s"] == 5


def test_switching_providers_same_interface():
    oa = build_llm(
        "openai",
        "m1",
        client=openai_client([openai_delta("안녕"), openai_terminal(openai_response())]),
    )
    an = build_llm(
        "anthropic",
        "c1",
        client=anthropic_client([anthropic_text("안녕")], anthropic_message()),
    )
    args = dict(static_system="s", dynamic_context="c", user_utterance="u")
    r1 = asyncio.run(oa.generate(**args))
    r2 = asyncio.run(an.generate(**args))
    assert [f.name for f in dataclasses.fields(r1)] == [f.name for f in dataclasses.fields(r2)]
    assert set(r1.raw) == set(r2.raw)
    assert r1.error is None and r2.error is None


# ------------------------------------------------------- SCRUM-215 사고·effort


def test_anthropic_reads_thinking_effort_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_THINKING", "adaptive")
    monkeypatch.setenv("ANTHROPIC_EFFORT", "low")
    e = build_llm("anthropic", "c1", client=object())
    assert e.settings["thinking"] == "adaptive"
    assert e.settings["effort"] == "low"


def test_anthropic_kwargs_override_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_EFFORT", "low")
    e = build_llm("anthropic", "c1", client=object(), effort="high")
    assert e.settings["effort"] == "high"


def test_anthropic_empty_env_means_default(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_THINKING", "")
    monkeypatch.setenv("ANTHROPIC_EFFORT", "")
    e = build_llm("anthropic", "c1", client=object())
    assert e.settings["thinking"] == "disabled"
    assert e.settings["effort"] is None


def test_openai_ignores_anthropic_settings():
    e = build_llm("openai", "m1", client=object(), thinking="adaptive", effort="low")
    assert isinstance(e, OpenAIEngine)
    assert "thinking" not in e.settings and "effort" not in e.settings


# ------------------------------------------------------- SCRUM-215 운영 기본 조합


def test_defaults_to_operating_combo(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    e = build_llm()
    assert isinstance(e, AnthropicEngine)
    assert e.model == DEFAULT_MODEL == "claude-haiku-5-5"
    assert DEFAULT_PROVIDER == "anthropic"
    assert e.settings["thinking"] == "disabled"
    assert e.settings["effort"] is None


def test_empty_provider_env_means_default(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    assert build_llm().model == DEFAULT_MODEL


def test_env_model_overrides_default(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "claude-x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    assert build_llm().model == "claude-x"


def test_default_model_not_used_for_other_provider(monkeypatch):
    # openai 만 고르고 모델을 빠뜨리면 haiku 로 새지 않고 멈춘다.
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with pytest.raises(ValueError, match="LLM_MODEL"):
        build_llm()
