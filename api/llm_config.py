"""운영 서버가 쓸 LLM 엔진과 페르소나를 고른다 (SCRUM-215).

    LLM_PROVIDER, LLM_MODEL   공급사·모델 (llm/factory.py). 비우면 anthropic / claude-haiku-5-5
    LLM_PERSONA               페르소나 (context/persona.py). 비우면 v2
    ANTHROPIC_THINKING, ANTHROPIC_EFFORT, OPENAI_REASONING_EFFORT   생성 설정. 비워 두는 것이 평가한 값

품질은 모델·페르소나·생성 설정을 묶어서 쟀다. 그래서 평가한 조합(MEASURED)이 아니면
서버는 뜨되 경고 로그를 남긴다. 실험이나 되돌리기 중일 수 있으니 막지는 않는다.
모르는 페르소나 이름은 오타일 가능성이 커서 resolve_persona 가 ValueError 로 멈춘다.

fastapi 없이 import 된다. api/server.py 의 build_service() 가 이 모듈을 쓴다.
"""

from __future__ import annotations

import logging

from context.persona import resolve_persona
from core.interfaces import LLMEngine
from llm.factory import build_llm

_log = logging.getLogger(__name__)

# (공급사, 모델, 페르소나) -> 평가 때의 생성 설정. 여기 적힌 키만 비교한다.
MEASURED: dict[tuple[str, str, str], dict] = {
    # SCRUM-214 docs/SCRUM-214_모델_비교.md
    ("openai", "gpt-5.4-mini", "v1"): {"reasoning_effort": None},
    # SCRUM-215 docs/SCRUM-215_haiku_튜닝.md
    ("anthropic", "claude-haiku-5-5", "v2"): {"thinking": "disabled", "effort": None},
}


def ensure_api_logging() -> None:
    """api.* 로거의 INFO 가 서버 콘솔에 보이도록 처리기를 단다.

    uvicorn 은 자기(uvicorn.*) 로거만 설정한다. 그대로 두면 "어떤 LLM 조합으로 떴는지" 같은
    INFO 가 버려진다. 루트 로거를 건드리면 SDK(httpx) 의 요청 로그까지 쏟아지므로 api 아래만 연다.
    여러 번 불러도 처리기는 하나만 단다.
    """
    log = logging.getLogger("api")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def is_measured(engine: LLMEngine, persona: str) -> bool:
    """엔진과 페르소나가 평가한 조합과 같은지.

    Args:
        engine: 만들어진 LLM 엔진. settings 속성이 없으면(예: Gemini) 평가하지 않은 것으로 본다.
        persona: 페르소나 이름.

    Returns:
        평가한 조합이고 생성 설정도 같으면 True.
    """
    settings = getattr(engine, "settings", None)
    if not isinstance(settings, dict):
        return False
    expected = MEASURED.get((settings.get("provider"), getattr(engine, "model", None), persona))
    if expected is None:
        return False
    return all(settings.get(k) == v for k, v in expected.items())


def build_serving_llm() -> tuple[LLMEngine, str]:
    """환경변수로 엔진과 페르소나를 고르고, 평가하지 않은 조합이면 경고한다.

    Returns:
        (LLM 엔진, 페르소나 이름).

    Raises:
        ValueError: 모르는 공급사·페르소나, 모델명 없음, API 키 없음.
    """
    persona = resolve_persona()
    engine = build_llm()
    settings = getattr(engine, "settings", {})
    # 엔진마다 공급사 이름(name)이 있다. settings 가 없는 Gemini 도 "gemini" 로 찍힌다.
    provider = getattr(engine, "name", type(engine).__name__)
    combo = f"{provider} / {getattr(engine, 'model', '?')} / {persona}"
    if is_measured(engine, persona):
        _log.info("LLM 조합: %s (평가한 조합)", combo)
    else:
        measured = ", ".join("/".join(k) for k in MEASURED)
        _log.warning(
            "평가하지 않은 LLM 조합으로 동작한다: %s, 설정 %s. 평가한 조합: %s (생성 설정은 비워 둔 값)",
            combo,
            settings,
            measured,
        )
    return engine, persona
