"""운영 서버의 LLM·페르소나 조립과 '평가하지 않은 조합' 경고 (SCRUM-215).

api/server.py 는 fastapi 가 있어야 import 되므로, 조립 로직은 api/llm_config.py 에서 따로 확인한다.
더미 키로 어댑터만 만들고 호출은 하지 않는다.
"""

from __future__ import annotations

import logging

import pytest

from api.llm_config import MEASURED, build_serving_llm, ensure_api_logging, is_measured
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
    monkeypatch.setenv("LLM_PERSONA", "v9")
    with pytest.raises(ValueError, match="v9"):
        build_serving_llm()


def test_engine_without_settings_is_unmeasured():
    class NoSettings:
        model = "gemini-x"

    assert is_measured(NoSettings(), "v1") is False


def test_gemini_label_uses_engine_name(monkeypatch, caplog):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    build_serving_llm()
    msgs = warnings(caplog)
    assert len(msgs) == 1
    assert "gemini / " in msgs[0] and "GeminiEngine" not in msgs[0]


def test_api_logging_shows_info():
    # uvicorn 은 자기 로거만 설정하므로, 어떤 조합으로 떴는지(INFO)가 보이게 api 로거에 처리기를 단다.
    log = logging.getLogger("api")
    saved = (list(log.handlers), log.level)
    try:
        log.handlers.clear()
        ensure_api_logging()
        ensure_api_logging()  # 두 번 불러도 처리기는 하나
        assert len(log.handlers) == 1
        assert logging.getLogger("api.llm_config").isEnabledFor(logging.INFO)
    finally:
        log.handlers[:] = saved[0]
        log.setLevel(saved[1])


def test_v3_not_measured_yet():
    """v3 는 운영 반영 이슈에서 서버 경로까지 잰 뒤 넣는다 (SCRUM-219)."""
    assert ("anthropic", "claude-haiku-5-5", "v3") not in MEASURED
