"""LLM 어댑터 공통 함수.

공급사 간 비교가 공정하려면 같은 프롬프트를 보내야 한다. 프롬프트 조립을 여기 한 곳에 둔다.
벤더 예외 분류는 SDK 클래스를 import 하지 않고 속성과 클래스 이름만 본다. 어느 SDK 를
설치했든 같은 코드로 분류되고, 테스트는 가짜 예외로 돈다.
"""

from __future__ import annotations


def user_prompt(dynamic_context: str, user_utterance: str) -> str:
    """가변 컨텍스트와 이번 발화를 사용자 프롬프트 하나로 묶는다.

    Args:
        dynamic_context: 프로필 + 이력 (build_dynamic_context 결과).
        user_utterance: 이번 턴 아이 발화.

    Returns:
        모든 어댑터가 그대로 보내는 사용자 프롬프트.
    """
    return f"{dynamic_context}\n\n아이의 말: {user_utterance}"


def classify_error(exc: BaseException) -> str:
    """벤더 예외를 분류 코드로 바꾼다.

    상태 코드가 있으면 그것으로, 없으면 클래스 계층의 이름으로 판단한다.
    SDK 의 타임아웃 예외는 연결 예외의 하위 클래스이므로 타임아웃을 먼저 본다.

    Args:
        exc: 어댑터가 잡은 예외.

    Returns:
        rate_limit / api_status / timeout / connection / unknown 중 하나.
    """
    status = getattr(exc, "status_code", None)
    if status == 429:
        return "rate_limit"
    if status is not None:
        return "api_status"
    names = [c.__name__ for c in type(exc).__mro__]
    if any("Timeout" in n for n in names):
        return "timeout"
    if any("Connection" in n for n in names):
        return "connection"
    return "unknown"


def error_detail(exc: BaseException) -> dict:
    """결과에 남길 예외 정보. 메시지에는 프롬프트 원문이 섞일 수 있어 남기지 않는다.

    Args:
        exc: 어댑터가 잡은 예외.

    Returns:
        {"type": 예외 클래스명, "status_code": 상태 코드 또는 None}.
    """
    return {"type": type(exc).__name__, "status_code": getattr(exc, "status_code", None)}
