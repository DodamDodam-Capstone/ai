"""
OpenAI 구현체 (Responses API, 스트리밍).

[중요] 모델 문자열은 하드코딩하지 않음. 호출부(llm/factory.py)가 LLM_MODEL 로 넘긴다.

이 모듈은 환경변수를 읽기만 하고 .env 를 로드하지 않음. 로드는 진입점의 책임.

핵심 포인트:
1) 스트리밍으로 받아 첫 텍스트 조각까지의 시간(ttft_ms)을 잰다. 텍스트는 종료 이벤트의
   최종 응답에서 꺼낸다. get_final_response() 는 completed 가 아니면 예외를 내므로
   completed / incomplete / failed 종료 이벤트를 직접 받는다.
2) store=False. 응답을 OpenAI 쪽에 저장하지 않는다. 13세 미만 개인정보는 데이터 보존을
   끈 상태에서만 처리하라는 OpenAI 지침을 고려했다.
3) 추론 모델은 추론 토큰도 max_output_tokens 에 포함된다. 상한이 작으면 추론에 다 써서
   빈 답이 나올 수 있으므로 reasoning_effort 를 모델이 지원하는 최저값으로 둘 것.
   None 이면 reasoning 인자를 보내지 않는다 (비추론 모델은 이 인자를 거부한다).
4) temperature 등 샘플링 인자는 보내지 않는다. 공급사 기본값으로 비교한다.
5) 벤더 예외는 밖으로 던지지 않고 LLMResult.error 로 돌려준다.
"""

from __future__ import annotations

import logging
import os
import time

from core.interfaces import MAX_OUTPUT_TOKENS, LLMEngine, LLMResult
from llm.common import classify_error, error_detail, user_prompt

_log = logging.getLogger(__name__)

_TERMINAL = ("response.completed", "response.incomplete", "response.failed")


class OpenAIEngine(LLMEngine):
    name = "openai"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int | None = None,
        client=None,
    ):
        """OpenAI 어댑터를 만든다.

        Args:
            model: 모델명. PRICING 조회 키로도 쓴다.
            api_key: API 키. 없으면 환경변수 OPENAI_API_KEY.
            reasoning_effort: 추론 강도. None 이면 보내지 않는다.
            timeout_s: 요청 제한 시간(초).
            max_retries: SDK 재시도 횟수. None 이면 SDK 기본값.
            client: 주입할 클라이언트 (테스트용). None 이면 AsyncOpenAI 를 만든다.
        """
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        if client is None:
            from openai import AsyncOpenAI

            kwargs = {"api_key": api_key or os.environ["OPENAI_API_KEY"], "timeout": timeout_s}
            if max_retries is not None:
                kwargs["max_retries"] = max_retries
            client = AsyncOpenAI(**kwargs)
        self._client = client

    @property
    def settings(self) -> dict:
        """결과 파일에 남길 생성 설정."""
        return {
            "provider": "openai",
            "reasoning_effort": self.reasoning_effort,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
        }

    async def count_input_tokens(
        self, *, static_system: str, dynamic_context: str, user_utterance: str
    ) -> int:
        result = await self._client.responses.input_tokens.count(
            model=self.model, instructions=static_system,
            input=user_prompt(dynamic_context, user_utterance),
        )
        return result.input_tokens

    async def generate(
        self,
        *,
        static_system: str,
        dynamic_context: str,
        user_utterance: str,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        thinking: bool = False,
    ) -> LLMResult:
        kwargs = dict(
            model=self.model,
            instructions=static_system,
            input=user_prompt(dynamic_context, user_utterance),
            max_output_tokens=max_output_tokens,
            store=False,
        )
        if self.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}

        raw: dict = {"ttft_ms": None, "cached_tokens": 0, "reasoning_tokens": 0}
        if thinking:
            # 이번 범위에서는 지원하지 않는다. 오케스트레이터는 항상 False 를 넘긴다.
            raw["thinking_ignored"] = True

        t0 = time.perf_counter()
        final = None
        errored = False
        try:
            async with self._client.responses.stream(**kwargs) as stream:
                # 종료 이벤트 뒤에도 break 하지 않고 끝까지 읽는다. 본문을 덜 읽고 닫으면
                # HTTP/1.1 연결이 풀로 돌아가지 않아 매 사례 새 연결 비용이 지연에 섞인다.
                async for event in stream:
                    if event.type == "response.output_text.delta":
                        if raw["ttft_ms"] is None:
                            raw["ttft_ms"] = (time.perf_counter() - t0) * 1000
                    elif event.type in _TERMINAL:
                        final = event.response
                    elif event.type == "error":
                        errored = True
        except Exception as e:
            _log.warning("OpenAI 호출 실패 error=%s", type(e).__name__)
            raw["latency_ms"] = (time.perf_counter() - t0) * 1000
            raw["error_detail"] = error_detail(e)
            return LLMResult(text="", model=self.model, raw=raw, error=classify_error(e))
        raw["latency_ms"] = (time.perf_counter() - t0) * 1000

        if errored or final is None or final.status == "failed":
            # 오류 이벤트, 종료 이벤트 없이 끊김, 실패 응답. 받은 조각은 답으로 쓰지 않는다.
            raw["error_detail"] = {"type": "stream", "status_code": None}
            if final is not None:
                raw["finish_reason"] = "failed"
            return LLMResult(text="", model=self.model, raw=raw, error="stream")

        reason = getattr(final.incomplete_details, "reason", None)
        raw["finish_reason"] = f"{final.status}:{reason}" if reason else final.status
        raw["resolved_model"] = final.model
        usage = final.usage
        if usage is not None:
            raw["cached_tokens"] = getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
            raw["reasoning_tokens"] = (
                getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0
            )

        return LLMResult(
            text=(final.output_text or "").strip(),
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            model=self.model,
            blocked_by_vendor=reason == "content_filter" or _has_refusal(final),
            raw=raw,
        )


def _has_refusal(response) -> bool:
    """출력에 거절(refusal) 항목이 있는지."""
    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "refusal":
                return True
    return False
