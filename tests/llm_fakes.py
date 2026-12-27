"""OpenAI·Anthropic SDK 스트리밍 클라이언트의 가짜 구현 (테스트 전용).

어댑터가 실제로 읽는 메서드와 필드만 흉내 낸다. 네트워크와 API 키 없이 돈다.
"""

from __future__ import annotations

from types import SimpleNamespace


class _Stream:
    """이벤트를 차례로 내보내다가 지정한 위치에서 예외를 던지는 비동기 스트림."""

    def __init__(self, events, *, fail_at: int | None = None, exc=None, final=None):
        self._events = list(events)
        self._fail_at = fail_at
        self._exc = exc
        self._final = final
        self.exhausted = False  # 끝까지 읽혔는지 (HTTP/1.1 연결 재사용 조건)

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for i, ev in enumerate(self._events):
            if self._fail_at is not None and i == self._fail_at:
                raise self._exc
            yield ev
        if self._fail_at is not None and self._fail_at >= len(self._events):
            raise self._exc
        self.exhausted = True

    async def get_final_message(self):
        return self._final


class _Manager:
    def __init__(self, stream, enter_exc=None):
        self._stream = stream
        self._enter_exc = enter_exc

    async def __aenter__(self):
        if self._enter_exc is not None:
            raise self._enter_exc
        return self._stream

    async def __aexit__(self, *exc):
        return False


class _Endpoint:
    def __init__(self, stream, enter_exc=None):
        self.calls: list[dict] = []
        self._stream = stream
        self._enter_exc = enter_exc

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        return _Manager(self._stream, self._enter_exc)


# ------------------------------------------------------------------ OpenAI


def openai_response(
    text="안녕!",
    *,
    status="completed",
    reason=None,
    input_tokens=50,
    output_tokens=5,
    cached=10,
    reasoning=0,
    model="m1-2026-01-01",
    refusal=False,
):
    """Responses API 의 최종 Response 를 흉내 낸 객체."""
    content = [SimpleNamespace(type="refusal", refusal="못 해요")] if refusal else []
    return SimpleNamespace(
        output_text=text,
        status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        model=model,
        output=[SimpleNamespace(type="message", content=content)],
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_tokens_details=SimpleNamespace(cached_tokens=cached),
            output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
        ),
    )


def openai_delta(text: str):
    return SimpleNamespace(type="response.output_text.delta", delta=text)


def openai_terminal(response, kind="completed"):
    return SimpleNamespace(type=f"response.{kind}", response=response)


def openai_client(events, *, fail_at=None, exc=None, enter_exc=None):
    """client.responses.stream(**kw) 를 흉내 낸 클라이언트. 호출 인자는 .responses.calls."""
    endpoint = _Endpoint(_Stream(events, fail_at=fail_at, exc=exc), enter_exc)
    return SimpleNamespace(responses=endpoint)


# --------------------------------------------------------------- Anthropic


def anthropic_message(
    text="안녕!",
    *,
    stop_reason="end_turn",
    input_tokens=50,
    output_tokens=5,
    cache_read=10,
    thinking_tokens=None,
    model="c1-2026-01-01",
    thinking_block=None,
):
    """Messages API 의 최종 Message 를 흉내 낸 객체. thinking_block 이 있으면 사고 블록을 앞에 둔다."""
    blocks = [SimpleNamespace(type="text", text=text)] if text else []
    if thinking_block is not None:
        blocks.insert(0, SimpleNamespace(type="thinking", thinking=thinking_block, signature="sig"))
    return SimpleNamespace(
        content=blocks,
        stop_reason=stop_reason,
        model=model,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            output_tokens_details=(
                SimpleNamespace(thinking_tokens=thinking_tokens)
                if thinking_tokens is not None
                else None
            ),
        ),
    )


def anthropic_text(text: str):
    return SimpleNamespace(type="text", text=text)


def anthropic_client(events, final, *, fail_at=None, exc=None, enter_exc=None):
    """client.messages.stream(**kw) 를 흉내 낸 클라이언트. 호출 인자는 .messages.calls."""
    stream = _Stream(events, fail_at=fail_at, exc=exc, final=final)
    return SimpleNamespace(messages=_Endpoint(stream, enter_exc))


class RateLimitErr(Exception):
    status_code = 429


class ConnectionErr(Exception):
    """이름에 Connection 이 들어가 connection 으로 분류된다."""
