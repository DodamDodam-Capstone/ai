"""환경변수로 LLM 공급사와 모델을 고른다.

    LLM_PROVIDER             openai / anthropic / gemini. 없으면 운영 기본 공급사 (DEFAULT_PROVIDER)
    LLM_MODEL                모델명. 없으면 운영 기본 공급사일 때만 DEFAULT_MODEL.
                             OpenAI 는 기본값이 없다. Gemini 는 GEMINI_MODEL·어댑터 기본값을 본다
    OPENAI_REASONING_EFFORT  OpenAI 추론 강도. 없으면 보내지 않는다
    ANTHROPIC_THINKING       Anthropic 사고. disabled(기본) / adaptive
    ANTHROPIC_EFFORT         Anthropic 생성 강도. 없으면 보내지 않는다
    ANTHROPIC_PROMPT_CACHE   1 이면 페르소나를 프롬프트 캐싱한다. 없으면 끈다
    {OPENAI,ANTHROPIC,GEMINI}_API_KEY

운영 기본 조합(공급사·모델)은 이 모듈의 두 상수에만 둔다. 어댑터에는 기본 모델이 없다.
페르소나 기본값은 context.persona.DEFAULT_PERSONA 에 있다. 셋은 SCRUM-215 에서 함께 잰
조합(haiku · v2 · 사고 끔)이므로 하나만 바꾸지 말 것.

API 키가 없으면 어댑터를 만들기 전에 멈춘다. 평가 100건이 전부 오류로 쌓이는 대신
실행 전에 무엇이 빠졌는지 알려 주기 위해서다. 어댑터 모듈은 함수 안에서 import 해
쓰지 않는 공급사의 SDK 를 불러오지 않는다.

이 모듈은 .env 를 로드하지 않는다. 로드는 진입점의 책임.
"""

from __future__ import annotations

import os

from core.interfaces import LLMEngine

PROVIDERS = ("openai", "anthropic", "gemini")

# 운영 기본 조합. SCRUM-215 평가 결과 (docs/SCRUM-215_haiku_튜닝.md).
DEFAULT_PROVIDER = "anthropic"
DEFAULT_MODEL = "claude-haiku-5-5"

_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def build_llm(provider: str | None = None, model: str | None = None, **kwargs) -> LLMEngine:
    """공급사 어댑터를 만든다.

    Args:
        provider: openai / anthropic / gemini. None 이면 LLM_PROVIDER, 그것도 없으면
            DEFAULT_PROVIDER.
        model: 모델명. None 이면 LLM_MODEL, 그것도 없으면 기본 공급사일 때만 DEFAULT_MODEL.
            Gemini 는 GEMINI_MODEL·어댑터 기본값까지 본다.
        **kwargs: 어댑터 생성자에 넘길 인자 (timeout_s, max_retries, client,
            reasoning_effort, thinking, effort). 공급사에 맞지 않는 인자는 버린다.
            Gemini 는 받지 않는 인자를 무시한다.

    Returns:
        LLMEngine 구현체.

    Raises:
        ValueError: 모르는 공급사, 모델명 없음, API 키 없음.
    """
    provider = provider or os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER
    if provider not in PROVIDERS:
        raise ValueError(f"모르는 LLM 공급사입니다: {provider} (가능: {', '.join(PROVIDERS)})")
    # get(키, 기본값) 이 아니라 or 로 받는다. 빈 문자열 환경변수를 없는 것으로 보기 위해서다.
    model = model or os.environ.get("LLM_MODEL") or None
    if model is None and provider == DEFAULT_PROVIDER:
        model = DEFAULT_MODEL

    key_env = _KEY_ENV[provider]
    if kwargs.get("client") is None and not os.environ.get(key_env):
        raise ValueError(f"{key_env} 가 없습니다. .env 에 {provider} API 키를 넣으세요.")

    if provider == "gemini":
        from llm.gemini import GeminiEngine

        return GeminiEngine(model=model or os.environ.get("GEMINI_MODEL") or None)

    if not model:
        raise ValueError(f"{provider} 모델명이 없습니다. 인자나 LLM_MODEL 로 지정하세요.")

    if provider == "openai":
        from llm.openai import OpenAIEngine

        kwargs.pop("thinking", None)
        kwargs.pop("effort", None)
        kwargs.pop("prompt_cache", None)
        if kwargs.get("reasoning_effort") is None:
            kwargs["reasoning_effort"] = os.environ.get("OPENAI_REASONING_EFFORT") or None
        return OpenAIEngine(model, **kwargs)

    from llm.anthropic import AnthropicEngine

    kwargs.pop("reasoning_effort", None)
    for arg, env in (("thinking", "ANTHROPIC_THINKING"), ("effort", "ANTHROPIC_EFFORT")):
        if kwargs.get(arg) is None:
            value = os.environ.get(env) or None
            if value is None:
                kwargs.pop(arg, None)
            else:
                kwargs[arg] = value
    if kwargs.get("prompt_cache") is None:
        kwargs["prompt_cache"] = os.environ.get("ANTHROPIC_PROMPT_CACHE") == "1"
    return AnthropicEngine(model, **kwargs)
