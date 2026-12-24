"""LLM 어댑터 공통 함수: 프롬프트 조립과 벤더 예외 분류.

공급사마다 프롬프트가 다르면 모델 비교가 불공정해진다. 예외 분류는 SDK 클래스를
import 하지 않고 속성과 이름만 본다.
"""

from __future__ import annotations

from core.interfaces import LLMResult
from llm.common import classify_error, error_detail, user_prompt


def test_user_prompt_matches_gemini_format():
    assert user_prompt("[ctx]", "안녕") == "[ctx]\n\n아이의 말: 안녕"


def test_classify_error():
    class E(Exception): ...

    class RateLimit(Exception):
        status_code = 429

    class ServerErr(Exception):
        status_code = 500

    class APITimeoutError(Exception): ...

    class APIConnectionError(Exception): ...

    assert classify_error(RateLimit()) == "rate_limit"
    assert classify_error(ServerErr()) == "api_status"
    assert classify_error(APITimeoutError()) == "timeout"
    assert classify_error(APIConnectionError()) == "connection"
    assert classify_error(E()) == "unknown"


def test_classify_error_uses_base_class_names():
    # SDK 의 APITimeoutError 는 APIConnectionError 의 하위 클래스다. 타임아웃이 먼저.
    class APIConnectionError(Exception): ...

    class APITimeoutError(APIConnectionError): ...

    class ReadTimeoutSub(APITimeoutError): ...

    assert classify_error(ReadTimeoutSub()) == "timeout"


def test_error_detail_has_no_message():
    class ServerErr(Exception):
        status_code = 500

    d = error_detail(ServerErr("아이 발화 원문"))
    assert d == {"type": "ServerErr", "status_code": 500}


def test_llm_result_error_defaults_none():
    assert LLMResult(text="x").error is None
