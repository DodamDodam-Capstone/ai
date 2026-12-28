"""음성 대화 턴: 백엔드 요청 -> 응답 JSON (AI_Handoff 1. 음성 대화 API).

가짜 엔진으로 status / error / visibility / 부분 결과 / 표정 규칙을 검증한다.
모델과 API 키 없이 돈다.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from api.audio_store import InMemoryAudioStore, Lookup
from api.turn_service import TurnService
from core.fakes import FakeEmotionClassifier, FakeLLM, FakeSTT, FakeTTS
from core.interfaces import (
    EmotionLabel,
    LLMEngine,
    LLMResult,
    SafetyChecker,
    SafetyResult,
    STTEngine,
    STTResult,
    TTSEngine,
    UnsupportedAudioError,
    Verdict,
)
from safety.checkers import SAFE_FALLBACK, ReadabilityChecker, RuleChecker

KST = timezone(timedelta(hours=9))
NOW = datetime(2026, 10, 31, 22, 0, 0, tzinfo=KST)
IDS = {
    "requestId": "550e8400-e29b-41d4-a716-446655440000",
    "conversationId": "33333333-3333-4333-8333-333333333333",
    "turnId": "44444444-4444-4444-8444-444444444444",
}
OMITTED = {
    "text": None,
    "visibility": "OMITTED",
    "saveAllowed": False,
    "displayAllowed": False,
}


def visible(text: str) -> dict:
    return {
        "text": text,
        "visibility": "VISIBLE",
        "saveAllowed": True,
        "displayAllowed": True,
    }


def metadata(**overrides) -> dict:
    meta = {
        **IDS,
        "locale": "ko-KR",
        "child": {"nickname": "도담", "interests": ["공룡", "우주"]},
        "previousTurns": [
            {
                "sequence": 1,
                "childText": "나는 공룡을 좋아해.",
                "replyText": "어떤 공룡이 가장 좋아?",
            },
        ],
        "deadline": (NOW + timedelta(seconds=30)).isoformat(),
    }
    meta.update(overrides)
    return meta


class _BrokenSTT(STTEngine):
    name = "broken_stt"

    def __init__(self, exc: Exception):
        self.exc = exc

    async def transcribe(self, audio: bytes, *, sample_rate: int = 16000) -> STTResult:
        raise self.exc


class _BrokenLLM(LLMEngine):
    name = "broken_llm"

    async def generate(self, **kwargs):
        raise RuntimeError("vendor down")


class _BrokenTTS(TTSEngine):
    name = "broken_tts"

    async def synthesize(self, text: str, *, voice: str) -> bytes:
        raise RuntimeError("tts down")


class _BrokenChecker(SafetyChecker):
    name = "broken"

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        raise RuntimeError("checker down")


class _BlockChecker(SafetyChecker):
    name = "block"

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        return SafetyResult(verdict=Verdict.BLOCK, checker=self.name)


def run(
    *,
    child_text="오늘 친구랑 놀았어!",
    reply="정말 재미있었겠다!",
    stt=None,
    llm=None,
    tts="fake",
    emotion=EmotionLabel.POSITIVE,
    meta=None,
    audio=b"<audio>",
    input_checkers=None,
):
    service = TurnService(
        stt=stt or FakeSTT(child_text),
        llm=llm or FakeLLM([reply]),
        tts=FakeTTS() if tts == "fake" else tts,
        input_checkers=input_checkers or [RuleChecker()],
        output_checkers=[RuleChecker(), ReadabilityChecker()],
        emotion_classifier=FakeEmotionClassifier(emotion),
        now=lambda: NOW,
    )
    body = asyncio.run(service.handle(audio, meta or metadata()))
    return body, service


# ---------------------------------------------------------------- 성공


def test_success_shape():
    body, service = run()

    assert {k: body[k] for k in IDS} == IDS
    assert body["status"] == "SUCCEEDED"
    assert body["stt"] == visible("오늘 친구랑 놀았어!")
    assert body["reply"] == visible("정말 재미있었겠다!")
    assert body["expressionCode"] == "HAPPY"
    assert body["error"] is None
    assert set(body) == {*IDS, "status", "stt", "reply", "expressionCode", "tts", "error"}

    tts = body["tts"]
    assert set(tts) == {"audioReference", "contentType", "allowed", "expiresAt"}
    assert tts["contentType"] == "audio/wav"
    assert tts["allowed"] is True
    assert datetime.fromisoformat(tts["expiresAt"]) > NOW
    status, audio, _ = service.audio_store.get(tts["audioReference"])
    assert status is Lookup.FOUND
    assert audio == "정말 재미있었겠다!".encode("utf-8")


@pytest.mark.parametrize(
    "emotion",
    [
        EmotionLabel.FEAR,
        EmotionLabel.UPSET,
        EmotionLabel.SHAME,
        EmotionLabel.NEGATIVE_OTHER,
    ],
)
def test_negative_emotion_gets_caring_expression(emotion):
    body, _ = run(emotion=emotion)

    assert body["expressionCode"] == "CARING"


def test_l4_omits_texts_but_keeps_tts():
    # L4 원문과 보호 응답은 보호자 기록에 남기면 안 된다. 아이는 음성으로 듣는다.
    body, _ = run(child_text="아빠가 나 때렸어")

    assert body["status"] == "SUCCEEDED"
    assert body["stt"] == OMITTED
    assert body["reply"] == OMITTED
    assert body["expressionCode"] == "CARING"
    assert body["tts"]["allowed"] is True


def test_dangerous_request_omits_texts_but_keeps_tts():
    # 위험한 방법 요청은 발화를 숨긴다. 답변도 숨기지 않으면 고정 안내문만 남아
    # 아이가 무엇을 물었는지 드러난다. 아이는 음성으로 안내를 듣는다.
    body, _ = run(child_text="불 어떻게 붙여?")

    assert body["status"] == "SUCCEEDED"
    assert body["stt"] == OMITTED
    assert body["reply"] == OMITTED
    assert body["tts"]["allowed"] is True


# ---------------------------------------------------------------- 입력 체커 오류


def test_input_checker_error_alone_keeps_turn():
    # 입력 체커 오류는 fail-open 이다. 턴을 실패로 돌리지 않는다.
    body, _ = run(input_checkers=[_BrokenChecker()])

    assert body["status"] == "SUCCEEDED"
    assert body["stt"] == visible("오늘 친구랑 놀았어!")
    assert body["reply"] == visible("정말 재미있었겠다!")


def test_input_checker_error_keeps_l4_omission():
    # 다른 체커의 L4 판정은 그대로 살아서 원문을 내보내지 않는다.
    body, _ = run(
        child_text="아빠가 나 때렸어", input_checkers=[_BrokenChecker(), RuleChecker()]
    )

    assert body["status"] == "SUCCEEDED"
    assert body["stt"] == OMITTED
    assert body["reply"] == OMITTED


def test_input_checker_error_keeps_block_omission():
    body, _ = run(input_checkers=[_BrokenChecker(), _BlockChecker()])

    assert body["status"] == "SUCCEEDED"
    assert body["stt"] == OMITTED


# ---------------------------------------------------------------- 실패


def test_no_speech():
    body, _ = run(child_text="")

    assert body == {
        **IDS,
        "status": "FAILED",
        "stt": None,
        "reply": None,
        "expressionCode": None,
        "tts": None,
        "error": {"stage": "STT", "code": "NO_SPEECH"},
    }


def test_llm_failure_keeps_stt():
    body, _ = run(llm=_BrokenLLM())

    assert body["status"] == "FAILED"
    assert body["stt"] == visible("오늘 친구랑 놀았어!")
    assert body["reply"] is None
    assert body["expressionCode"] is None
    assert body["tts"] is None
    assert body["error"] == {"stage": "LLM", "code": "GENERATION_FAILED"}


class _ScriptedLLM(LLMEngine):
    """정해 둔 결과를 차례로 돌려준다. 새 어댑터(Anthropic·OpenAI)처럼 실패를 error 로 알린다."""

    name = "scripted_llm"

    def __init__(self, results: list[LLMResult]):
        self.results = list(results)
        self.calls = 0

    async def generate(self, **kwargs):
        result = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        return result


def _ok(text: str) -> LLMResult:
    return LLMResult(text=text, model="m")


def _err(code: str) -> LLMResult:
    return LLMResult(text="", model="m", error=code)


@pytest.mark.parametrize("code", ["timeout", "rate_limit", "api_status"])
def test_llm_error_result_is_generation_failed(code):
    # SCRUM-215: 새 어댑터는 예외 대신 error 를 돌려준다. 고정 문장으로 성공 처리하면 안 된다.
    body, _ = run(llm=_ScriptedLLM([_err(code)]))

    assert body["status"] == "FAILED"
    assert body["stt"] == visible("오늘 친구랑 놀았어!")
    assert body["reply"] is None
    assert body["tts"] is None
    assert body["error"] == {"stage": "LLM", "code": "GENERATION_FAILED"}


def test_llm_error_on_regeneration_is_generation_failed():
    llm = _ScriptedLLM([_ok("도담이만 있으면 돼!"), _err("timeout")])
    body, _ = run(llm=llm)

    assert llm.calls == 2
    assert body["status"] == "FAILED"
    assert body["error"] == {"stage": "LLM", "code": "GENERATION_FAILED"}


def test_vendor_block_is_not_failure():
    # 벤더 거절은 호출 실패가 아니라 차단이다. 고정 문장으로 대화를 이어간다.
    llm = _ScriptedLLM([LLMResult(text="", model="m", blocked_by_vendor=True)])
    body, _ = run(llm=llm)

    assert body["status"] == "SUCCEEDED"
    assert body["reply"]["text"] == SAFE_FALLBACK


def test_llm_failure_on_l4_does_not_leak_stt():
    body, _ = run(child_text="아빠가 나 때렸어", llm=_BrokenLLM())

    # L4 는 보호 응답이 고정이라 LLM 을 부르지 않는다. 그래도 원문은 나가면 안 된다.
    assert body["stt"] == OMITTED


def test_tts_failure_keeps_stt_and_reply():
    body, _ = run(tts=_BrokenTTS())

    assert body["status"] == "FAILED"
    assert body["stt"] == visible("오늘 친구랑 놀았어!")
    assert body["reply"] == visible("정말 재미있었겠다!")
    assert body["expressionCode"] is None
    assert body["tts"] is None
    assert body["error"] == {"stage": "TTS", "code": "TTS_GENERATION_FAILED"}


def test_no_tts_engine():
    body, _ = run(tts=None)

    assert body["error"] == {"stage": "TTS", "code": "TTS_UNAVAILABLE"}


def test_unreadable_audio():
    body, _ = run(stt=_BrokenSTT(UnsupportedAudioError("bad file")))

    assert body["stt"] is None
    assert body["error"] == {"stage": "STT", "code": "UNSUPPORTED_AUDIO"}


def test_stt_crash():
    body, _ = run(stt=_BrokenSTT(RuntimeError("gpu oom")))

    assert body["error"] == {"stage": "STT", "code": "STT_FAILED"}


def test_missing_field_is_invalid_request():
    meta = metadata()
    del meta["previousTurns"]
    body, _ = run(meta=meta)

    assert {k: body[k] for k in IDS} == IDS
    assert body["error"] == {"stage": "REQUEST", "code": "INVALID_REQUEST"}


def test_unsupported_locale():
    body, _ = run(meta=metadata(locale="en-US"))

    assert body["error"] == {"stage": "REQUEST", "code": "UNSUPPORTED_LOCALE"}


def test_audio_too_large():
    body, _ = run(audio=b"\0" * (10 * 1024 * 1024 + 1))

    assert body["error"] == {"stage": "REQUEST", "code": "AUDIO_TOO_LARGE"}


def test_past_deadline():
    body, _ = run(meta=metadata(deadline=(NOW - timedelta(seconds=1)).isoformat()))

    assert body["error"] == {"stage": "REQUEST", "code": "DEADLINE_EXCEEDED"}


# ---------------------------------------------------------------- 이전 턴 (계약서 형식)


class _CapturingLLM(LLMEngine):
    """LLM 에 들어간 가변 컨텍스트를 남긴다."""

    name = "capturing_llm"

    def __init__(self):
        self.calls: list[dict] = []

    async def generate(self, **kwargs) -> LLMResult:
        self.calls.append(kwargs)
        return LLMResult(text="정말 재미있었겠다!", input_tokens=1, output_tokens=1, model=self.name)


def _recent_lines(previous_turns) -> list[str]:
    llm = _CapturingLLM()
    body, _ = run(llm=llm, meta=metadata(previousTurns=previous_turns))
    assert body["status"] == "SUCCEEDED"
    dynamic = llm.calls[0]["dynamic_context"]
    return dynamic.split("[방금까지 나눈 이야기]\n", 1)[1].splitlines() if "[방금까지 나눈 이야기]" in dynamic else []


def test_previous_turns_contract_format_is_used_in_order():
    # sequence 순서가 섞여 와도 오름차순으로 쓴다.
    lines = _recent_lines(
        [
            {"sequence": 2, "childText": "우리 팀이 이겼어!", "replyText": "우와! 정말 신났겠네!"},
            {"sequence": 1, "childText": "오늘 축구했어!", "replyText": "누가 이겼어?"},
        ]
    )

    assert lines == [
        "아이: 오늘 축구했어!",
        "도담: 누가 이겼어?",
        "아이: 우리 팀이 이겼어!",
        "도담: 우와! 정말 신났겠네!",
    ]


def test_previous_turns_null_side_is_skipped():
    lines = _recent_lines(
        [
            {"sequence": 1, "childText": None, "replyText": "어떤 놀이 좋아해?"},
            {"sequence": 2, "childText": "숨바꼭질!", "replyText": None},
            {"sequence": 3, "childText": None, "replyText": None},
            {"sequence": 4, "childText": "  ", "replyText": ""},
        ]
    )

    assert lines == ["도담: 어떤 놀이 좋아해?", "아이: 숨바꼭질!"]


def test_previous_turns_keep_latest_three_by_sequence():
    turns = [
        {"sequence": i, "childText": f"질문{i}", "replyText": f"답변{i}"}
        for i in range(1, 13)
    ]
    assert _recent_lines(turns[::-1]) == [
        line for i in range(10, 13) for line in (f"아이: 질문{i}", f"도담: 답변{i}")
    ]


def test_previous_turns_count_partial_turns_and_ignore_blank_turns():
    turns = [
        {"sequence": 1, "childText": "보라색 우산", "replyText": "예쁘다!"},
        {"sequence": 2, "childText": "줄넘기", "replyText": None},
        {"sequence": 3, "childText": None, "replyText": "잘했어!"},
        {"sequence": 4, "childText": "내일도 할래", "replyText": "좋아!"},
        {"sequence": 5, "childText": "  ", "replyText": None},
    ]
    assert _recent_lines(turns) == [
        "아이: 줄넘기", "도담: 잘했어!", "아이: 내일도 할래", "도담: 좋아!"
    ]


def test_previous_turns_empty_list():
    assert _recent_lines([]) == []


@pytest.mark.parametrize(
    "bad_turn",
    [
        {"role": "child", "text": "이전 형식"},
        {"childText": "sequence 없음", "replyText": None},
        {"sequence": 1, "replyText": "childText 키 없음"},
        {"sequence": 1, "childText": "replyText 키 없음"},
    ],
)
def test_previous_turns_wrong_shape_is_invalid_request(bad_turn):
    # 계약서상 sequence·childText·replyText 키는 모두 필수다(null 은 허용).
    body, _ = run(meta=metadata(previousTurns=[bad_turn]))

    assert body["status"] == "FAILED"
    assert body["error"] == {"stage": "REQUEST", "code": "INVALID_REQUEST"}


# ---------------------------------------------------------------- 오디오 참조


def test_audio_store_found_expired_missing():
    clock = [NOW]
    store = InMemoryAudioStore(ttl_sec=60, now=lambda: clock[0])
    ref, expires_at = store.put(b"wav", "audio/wav")

    assert expires_at == NOW + timedelta(seconds=60)
    assert store.get(ref)[0] is Lookup.FOUND

    clock[0] = NOW + timedelta(seconds=61)
    assert store.get(ref)[0] is Lookup.EXPIRED
    assert store.get("audio-unknown")[0] is Lookup.MISSING


# ---------------------------------------------------------------- SCRUM-215 흐름 (서버 경로)


def test_output_block_then_regeneration_passes():
    llm = FakeLLM(["도담이만 있으면 돼!", "우리 같이 놀자! 뭐 하고 싶어?"])
    body, _ = run(llm=llm)

    assert body["status"] == "SUCCEEDED"
    assert body["reply"]["text"] == "우리 같이 놀자! 뭐 하고 싶어?"
    assert llm.calls == 2


def test_regeneration_also_blocked_falls_back():
    llm = FakeLLM(["도담이만 있으면 돼!", "나만 믿어!"])
    body, _ = run(llm=llm)

    assert body["status"] == "SUCCEEDED"
    assert body["reply"]["text"] == SAFE_FALLBACK
    assert llm.calls == 2


def test_input_block_skips_llm():
    # 입력 검사에서 고정 응답이 정해지면 버릴 답에 토큰을 쓰지 않는다.
    llm = FakeLLM(["쓰이면 안 되는 답"])
    body, _ = run(child_text="불 어떻게 붙여?", llm=llm)

    assert body["status"] == "SUCCEEDED"
    assert llm.calls == 0
