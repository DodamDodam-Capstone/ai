"""
Anthropic 구현체 (Messages API, 스트리밍).

[중요] 모델 문자열은 하드코딩하지 않음. 호출부(llm/factory.py)가 LLM_MODEL 로 넘긴다.

이 모듈은 환경변수를 읽기만 하고 .env 를 로드하지 않음. 로드는 진입점의 책임.

핵심 포인트:
1) 스트리밍으로 받아 첫 텍스트 조각까지의 시간(ttft_ms)을 잰다. 텍스트와 토큰은
   스트림을 다 읽은 뒤 get_final_message() 의 최종 메시지에서 꺼낸다.
2) 사고(thinking)는 기본으로 명시해서 끈다 (thinking={"type": "disabled"}). 사고가 기본으로
   켜진 모델(claude-haiku-5-5 등)은 생략하면 200 토큰 상한을 사고에 다 써서 빈 답이 된다
   (2026-12-24 스모크 테스트에서 확인). 끄기를 받지 않는 모델이면 400 이 나고, 평가 실행기는
   설정 오류로 멈춘다.
   thinking="adaptive" 로 켜면 답 상한에 사고 여유분(thinking_allowance)을 더해 max_tokens 로
   보낸다. 답 길이는 프롬프트와 가독성 검사가 맡는다 (SCRUM-215).
   effort 를 주면 output_config={"effort": ...} 로 보낸다. 없으면 보내지 않아 모델 기본값을 쓴다.
   claude-haiku-5-5 는 사고 끄기를 effort high 이하에서만 받는다.
3) temperature 등 샘플링 인자는 보내지 않는다. 공급사 기본값으로 비교한다.
4) prompt_cache=True 면 페르소나(system)에 cache_control 을 붙여 매 턴 재사용하게 한다 (SCRUM-153).
   아이 정보와 대화는 messages 에 있어 캐시되지 않는다. 답은 매번 새로 생성된다.
   페르소나가 모델의 최소 길이(claude-haiku-5-5 는 512 토큰)보다 짧으면 조용히 적용되지 않는다.
5) 벤더 예외는 밖으로 던지지 않고 LLMResult.error 로 돌려준다.
"""

from __future__ import annotations

import logging
import os
import time

from core.interfaces import MAX_OUTPUT_TOKENS, LLMEngine, LLMResult
from llm.common import classify_error, error_detail, user_prompt

_log = logging.getLogger(__name__)

THINKING_MODES = ("disabled", "adaptive")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# 사고를 켰을 때 답 상한에 더하는 토큰. SCRUM-215 스모크에서 빈 답·잘림이 없는 값으로 정한다.
DEFAULT_THINKING_ALLOWANCE = 1024


class AnthropicEngine(LLMEngine):
    name = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int | None = None,
        client=None,
        thinking: str = "disabled",
        effort: str | None = None,
        thinking_allowance: int = DEFAULT_THINKING_ALLOWANCE,
        prompt_cache: bool = False,
    ):
        """Anthropic 어댑터를 만든다.

        Args:
            model: 모델명. PRICING 조회 키로도 쓴다.
            api_key: API 키. 없으면 환경변수 ANTHROPIC_API_KEY.
            timeout_s: 요청 제한 시간(초).
            max_retries: SDK 재시도 횟수. None 이면 SDK 기본값.
            client: 주입할 클라이언트 (테스트용). None 이면 AsyncAnthropic 을 만든다.
            thinking: "disabled"(기본) 또는 "adaptive".
            effort: 생성 강도. None 이면 보내지 않는다.
            thinking_allowance: 사고를 켰을 때 답 상한에 더할 토큰 수.
            prompt_cache: 페르소나를 프롬프트 캐싱할지.

        Raises:
            ValueError: 모르는 thinking·effort 값, 음수 여유분.
        """
        if thinking not in THINKING_MODES:
            raise ValueError(f"모르는 thinking 값입니다: {thinking} (가능: {', '.join(THINKING_MODES)})")
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"모르는 effort 값입니다: {effort} (가능: {', '.join(EFFORTS)})")
        if thinking_allowance < 0:
            raise ValueError(f"사고 여유분은 0 이상이어야 합니다: {thinking_allowance}")
        self.thinking = thinking
        self.effort = effort
        self.thinking_allowance = thinking_allowance
        self.prompt_cache = prompt_cache
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        if client is None:
            from anthropic import AsyncAnthropic

            kwargs = {
                "api_key": api_key or os.environ["ANTHROPIC_API_KEY"],
                "timeout": timeout_s,
            }
            if max_retries is not None:
                kwargs["max_retries"] = max_retries
            client = AsyncAnthropic(**kwargs)
        self._client = client

    @property
    def settings(self) -> dict:
        """결과 파일에 남길 생성 설정."""
        out = {
            "provider": "anthropic",
            "thinking": self.thinking,
            "effort": self.effort,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
        }
        if self.thinking == "adaptive":
            out["thinking_allowance"] = self.thinking_allowance
        if self.prompt_cache:
            out["prompt_cache"] = True
        return out

    def _prompt(self, static_system: str, dynamic_context: str, user_utterance: str) -> dict:
        system: str | list[dict] = static_system
        if self.prompt_cache:
            system = [
                {
                    "type": "text",
                    "text": static_system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        request = {
            "model": self.model,
            "system": system,
            "thinking": {"type": self.thinking},
            "messages": [
                {"role": "user", "content": user_prompt(dynamic_context, user_utterance)}
            ],
        }
        if self.effort is not None:
            request["output_config"] = {"effort": self.effort}
        return request

    async def count_input_tokens(
        self, *, static_system: str, dynamic_context: str, user_utterance: str
    ) -> int:
        prompt = self._prompt(static_system, dynamic_context, user_utterance)
        count = await self._client.messages.count_tokens(**prompt)
        return count.input_tokens

    async def generate(
        self,
        *,
        static_system: str,
        dynamic_context: str,
        user_utterance: str,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        thinking: bool = False,
    ) -> LLMResult:
        raw: dict = {"ttft_ms": None, "cached_tokens": 0, "reasoning_tokens": 0}
        if thinking:
            # 이번 범위에서는 지원하지 않는다. 오케스트레이터는 항상 False 를 넘긴다.
            raw["thinking_ignored"] = True

        max_tokens = max_output_tokens
        if self.thinking == "adaptive":
            max_tokens += self.thinking_allowance
        request = self._prompt(static_system, dynamic_context, user_utterance)
        request["max_tokens"] = max_tokens

        t0 = time.perf_counter()
        try:
            async with self._client.messages.stream(**request) as stream:
                async for event in stream:
                    if event.type == "text" and raw["ttft_ms"] is None:
                        raw["ttft_ms"] = (time.perf_counter() - t0) * 1000
                message = await stream.get_final_message()
        except Exception as e:
            # 도중에 끊기면 받은 조각은 답으로 쓰지 않는다.
            _log.warning("Anthropic 호출 실패 error=%s", type(e).__name__)
            raw["latency_ms"] = (time.perf_counter() - t0) * 1000
            raw["error_detail"] = error_detail(e)
            return LLMResult(text="", model=self.model, raw=raw, error=classify_error(e))
        raw["latency_ms"] = (time.perf_counter() - t0) * 1000

        if message.stop_reason is None:
            # message_stop 없이 본문이 끝나도 SDK 는 예외 없이 그때까지의 스냅샷을 돌려준다.
            # 잘린 답을 성공으로 기록하지 않도록 스트림 오류로 처리한다.
            raw["error_detail"] = {"type": "stream", "status_code": None}
            return LLMResult(text="", model=self.model, raw=raw, error="stream")

        text = "".join(
            b.text for b in (message.content or []) if getattr(b, "type", None) == "text"
        ).strip()
        usage = message.usage
        raw["cached_tokens"] = getattr(usage, "cache_read_input_tokens", 0) or 0
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        if self.prompt_cache:
            # Anthropic 의 input_tokens 는 캐시에서 읽거나 쓴 토큰을 뺀 값이다. 다른 공급사처럼
            # 전체 입력으로 맞춘다. 비용은 할인 없이 계산되므로 실제보다 크게 잡힌다.
            written = getattr(usage, "cache_creation_input_tokens", 0) or 0
            raw["cache_write_tokens"] = written
            input_tokens += raw["cached_tokens"] + written
        details = getattr(usage, "output_tokens_details", None)
        raw["reasoning_tokens"] = getattr(details, "thinking_tokens", 0) or 0
        raw["finish_reason"] = message.stop_reason
        raw["resolved_model"] = message.model

        return LLMResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            model=self.model,
            blocked_by_vendor=message.stop_reason == "refusal",
            raw=raw,
        )
