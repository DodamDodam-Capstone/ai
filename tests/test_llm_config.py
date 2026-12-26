"""운영 서버의 LLM·페르소나 조립과 '평가하지 않은 조합' 경고 (SCRUM-215).

api/server.py 는 fastapi 가 있어야 import 되므로, 조립 로직은 api/llm_config.py 에서 따로 확인한다.
더미 키로 어댑터만 만들고 호출은 하지 않는다.
"""

from __future__ import annotations

import logging

import pytest

from api.llm_config import MEASURED, build_serving_llm, is_measured
from llm.anthropic import AnthropicEngine
from llm.openai import OpenAIEngine

_ENV = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_PERSONA",
    "OPENAI_REASONING_EFFORT",
    "ANTHROPIC_THINKING",
    "ANTHROPIC_EFFORT",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")


def warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_measured_combos():
    assert set(MEASURED) == {
        ("openai", "gpt-5.4-mini", "v1"),
        ("anthropic", "claude-haiku-5-5", "v2"),
    }


def test_default_is_measured(caplog):
    engine, persona = build_serving_llm()
    assert isinstance(engine, AnthropicEngine)
    assert engine.model == "claude-haiku-5-5"
    assert persona == "v2"
    assert warnings(caplog) == []


def test_mismatched_persona_warns(monkeypatch, caplog):
    monkeypatch.setenv("LLM_PERSONA", "v1")
    engine, persona = build_serving_llm()
    assert persona == "v1"
    msgs = warnings(caplog)
    assert len(msgs) == 1
    assert "claude-haiku-5-5" in msgs[0] and "v1" in msgs[0]


def test_mini_v1_is_measured(monkeypatch, caplog):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("LLM_PERSONA", "v1")
    engine, persona = build_serving_llm()
    assert isinstance(engine, OpenAIEngine)
    assert persona == "v1"
    assert warnings(caplog) == []


def test_anthropic_effort_warns(monkeypatch, caplog):
    monkeypatch.setenv("ANTHROPIC_EFFORT", "high")
    build_serving_llm()
    assert len(warnings(caplog)) == 1


def test_openai_reasoning_effort_warns(monkeypatch, caplog):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("LLM_PERSONA", "v1")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "low")
    build_serving_llm()
    assert len(warnings(caplog)) == 1


def test_unknown_persona_raises(monkeypatch):
    monkeypatch.setenv("LLM_PERSONA", "v3")
    with pytest.raises(ValueError, match="v3"):
        build_serving_llm()


def test_engine_without_settings_is_unmeasured():
    class NoSettings:
        model = "gemini-x"

    assert is_measured(NoSettings(), "v1") is False
