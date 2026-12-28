"""
턴 오케스트레이터

STT -> 안전(입력) -> LLM -> 안전(출력) -> TTS
정해진 질문은 LLM 대신 저장된 답변을 쓴다 (context/answer_cache.py).

[설계 원칙]
- 벤더 SDK는 여기서 import 하지 않고, 전부 인터페이스로만 다룬다.
- 모든 구간의 지연을 계측한다.
- 안전 판정은 전부 로그로 남긴다.
- 위 두가지는 P3 디벨롭에 사용한다.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from core.fixed_phrases import RETRY_REPLY, SAFE_FALLBACK
from core.interfaces import (
    MAX_OUTPUT_TOKENS,
    EmotionClassifier,
    EmotionSignal,
    LLMEngine,
    RiskLevel,
    RiskSignal,
    SafetyChecker,
    SafetyResult,
    STTEngine,
    TTSEngine,
    Verdict,
)
from context.answer_cache import find_answer
from context.persona import PERSONA, build_dynamic_context
from context.personalization import build_prompt_block
from emotion.signals import to_signal

_log = logging.getLogger(__name__)

# 감정 분류 태스크를 담아두는 자리. 오케스트레이터 인스턴스가 아니라 모듈에 두는 이유는
# 이 클래스가 턴마다 새로 생성되는 패턴(demo.py 참고)이라, 인스턴스에 두면 run() 이
# 반환되는 순간 레지스트리가 함께 사라지기 때문이다. 참조가 끊기면 이벤트 루프가
# 약한 참조만 들고 있다가 태스크를 완료 전에 수거할 수 있다.
_emotion_tasks: set[asyncio.Task] = set()


def _spawn_emotion(coro) -> None:
    """감정 분류를 백그라운드 태스크로 띄우고 참조를 유지한다.

    Args:
        coro: 실행할 코루틴.
    """
    task = asyncio.create_task(coro)
    _emotion_tasks.add(task)
    # 예외는 코루틴 안에서 이미 흡수하므로 여기서는 참조만 정리한다.
    task.add_done_callback(_emotion_tasks.discard)


async def drain_emotion_tasks() -> None:
    """떠 있는 감정 분류 태스크가 끝날 때까지 기다린다.

    asyncio.run() 으로 끝나는 짧은 스크립트(demo.py, smoke_gemini.py)와 테스트는
    메인 코루틴이 반환되는 순간 루프를 닫으면서 미완료 태스크를 그대로 버린다.
    장수 서버에서는 문제가 덜하지만, 그 환경에서 감정 로그가 안 찍히는 것을 버그로
    오인하지 않으려면 끝에서 한 번 비워줘야 한다.
    """
    while _emotion_tasks:
        await asyncio.gather(*tuple(_emotion_tasks), return_exceptions=True)


@dataclass
class TurnResult:
    """한 턴의 최종 산출물과 P3 분석에 필요한 계측값.

    Attributes:
        turn_id: 이 턴의 식별자. 턴 시작 시점에 발급한다. 로그 적재 시점이 아니라
            여기서 발급하는 이유는, 비동기로 갈라지는 감정 신호가 같은 값을 실어야
            백엔드가 둘을 상관지을 수 있기 때문이다.
        child_text: 아이 발화. STT 로 받아온 텍스트.
        reply_text: 안전 검사까지 통과한 최종 응답. 차단 시 대체 문장.
        audio: TTS 결과. synthesize=False 면 None.
        escalate: True 면 라우팅이 필요한 턴. **알림이 나간다는 뜻이 아니다.**
            누구에게 알릴지는 risk 를 받은 라우터가 정하며, L4 는 알림이 아예
            부적절할 수 있다.
        risk: 이번 턴의 위험 신호. 라우팅 담당에 넘기는 계약 객체.
        model: 응답을 생성한 모델 이름. 생성을 건너뛴 턴은 빈 문자열. (단가 비교용)
        safety_events: 검사 판정 전량 로그.
        timings_ms: 구간별 지연(ms). {stt, safety_in, cache, llm, tts} 키를 가질 수 있음.
            cache 는 저장된 답변을 찾은 턴에만 있고, 출력 안전 검사 시간을 포함한다.
        tokens: {input, output, cached} 토큰 수.
        cache_id: 저장된 답변을 썼으면 그 식별자. 아니면 빈 문자열.
    """

    child_text: str
    reply_text: str
    turn_id: str = ""
    audio: bytes | None = None
    escalate: bool = False
    risk: RiskSignal = field(default_factory=RiskSignal)
    model: str = ""
    safety_events: list[dict] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)
    cache_id: str = ""

    @property
    def total_ms(self) -> float:
        # 계측한 구간의 합.
        return sum(self.timings_ms.values())


class TurnOrchestrator:
    """구현체를 주입받아 한 턴을 실행.

    전부 인터페이스 타입으로 실행하므로, P3 벤치마크에서 엔진을 교체시 이 클래스는 수정 금지
    """

    def __init__(
        self,
        *,
        stt: STTEngine,
        llm: LLMEngine,
        tts: TTSEngine,
        input_checkers: list[SafetyChecker],
        output_checkers: list[SafetyChecker],
        max_regenerations: int = 1,
        emotion_classifier: EmotionClassifier | None = None,
        on_emotion: Callable[[EmotionSignal], None] | None = None,
        persona: str = PERSONA,
    ):
        """엔진 구현체를 주입받아 오케스트레이터를 구성.

        Args:
            stt: 음성 인식 엔진.
            llm: 응답 생성 엔진.
            tts: 음성 합성 엔진.
            input_checkers: 아이 발화를 검사할 체커들.
            output_checkers: 인공지능 응답을 검사할 체커들.
            max_regenerations: 출력 필터 실패 시 재생성 횟수. 총 시도 횟수는 값 + 1.
            emotion_classifier: 감정 분류기. None 이면 감정 분류를 하지 않는다.
            on_emotion: 조립된 신호를 받을 콜백. 오케스트레이터가 로거를 직접 import
                하지 않도록 적재는 호출부에 맡긴다. None 이면 감정 분류를 하지 않는다.
            persona: 시스템 프롬프트(static_system). 서버는 LLM_PERSONA 로 고른 것을 넘긴다.
                기본은 운영 기본 페르소나.
        """
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.input_checkers = input_checkers
        self.output_checkers = output_checkers
        self.max_regenerations = max_regenerations
        self.emotion_classifier = emotion_classifier
        self.on_emotion = on_emotion
        self.persona = persona

    async def run(
        self,
        audio: bytes,
        *,
        profile: dict,
        history: list[tuple[str, str]],
        memory: list[str] | None = None,
        synthesize: bool = True,
        child_id: str = "",
        previous_summaries: object = None,
        personalization_document: object = None,
    ) -> TurnResult:
        """오디오 한 덩어리를 받아 응답 오디오까지 생성 후 반환.

        Args:
            audio: 아이 발화 오디오 원본 바이트.
            profile: 아이 프로필. name 은 필수, age/interests/voice 는 선택.
            history: 최근 대화 이력. [(역할, 텍스트), ...] 형식.
            memory: 장기기억에서 검색해온 문장들. 없으면 None.
            synthesize: False 면 TTS 를 건너뜁니다. 텍스트만 필요한 벤치마크에서 사용.
            child_id: 익명화된 아이 식별자. 감정 신호에 실린다. 페르소나용 profile 과
                섞지 않으려고 따로 받는다.
            previous_summaries: 백엔드가 보낸 지난 대화 요약 목록. 형식이 틀려도
                예외를 내지 않고 개인화에서만 빠진다.
            personalization_document: 백엔드가 보낸 개인화 문서(문자열). 형식이
                틀려도 예외를 내지 않고 개인화에서만 빠진다.

        Returns:
            이번 턴의 결과를 담은 TurnResult.
        """
        timings: dict[str, float] = {}  # 지연률 측정용
        events: list[dict] = []  # 이벤트 확인용
        turn_id = str(uuid.uuid4())

        # 1. STT
        t = time.perf_counter()  # 성능 검증용 타이머
        stt_result = await self.stt.transcribe(audio)
        timings["stt"] = (time.perf_counter() - t) * 1000
        child_text = stt_result.text

        # 인식 실패(무음/잡음)는 정상 흐름으로 취급
        # LLM 을 호출하지 않고 되묻는 문장으로 조기 반환 (API 절약합시다. 돈 아껴야해요. 근.검.절.약.)
        if not child_text:
            return TurnResult(
                child_text="",
                reply_text=RETRY_REPLY,
                turn_id=turn_id,
                timings_ms=timings,
            )

        # 1-b. 감정 분류 (비동기, 안전 체계와 무관)
        # 조기 반환 뒤에 두면 빈 발화 스킵이 따로 분기를 짜지 않아도 성립한다.
        # 결과를 기다리지 않으므로 아래 구간들의 지연에 가산되지 않는다.
        if self.emotion_classifier is not None and self.on_emotion is not None:
            _spawn_emotion(
                self._classify_emotion(child_text, turn_id=turn_id, child_id=child_id)
            )

        # 2. 입력 안전 검사 (병렬)
        # 체커가 늘어나도 지연이 누적되지 않도록 gather 사용. 가장 느린 체커만큼만 지연.
        t = time.perf_counter()
        escalate = False
        risk = RiskSignal()
        forced_reply = None  # 값이 있으면 LLM 응답을 무시하고 해당 문장 반환
        results = await run_checkers(
            self.input_checkers, child_text, stage="input"
        )
        for r in results:
            events.append(_event("input", r, child_text))
            # 체커가 여럿이면 가장 높은 레벨을 채택한다. 같은 레벨이면 먼저 온 것을 둔다.
            if r.level > risk.level:
                risk = RiskSignal(
                    level=r.level,
                    categories=list(r.categories),
                    ongoing=r.ongoing,
                    alleged_target=r.alleged_target,
                    target_certain=r.target_certain,
                    # L4 는 지목된 어른이 누구인지 해소되기 전까지 알림을 막는다.
                    # 라우터가 해소에 성공한 뒤에만 이 값을 뒤집을 수 있다.
                    notify_allowed=r.level < RiskLevel.L4,
                )
            if r.verdict is Verdict.ESCALATE:
                # 라우팅 대상 턴. 대화는 계속한다.
                # replacement 가 없으면 LLM 응답을 그대로 사용 (침묵보다 대화 유지가 안전)
                escalate = True
                forced_reply = r.replacement or forced_reply
            elif r.verdict is Verdict.BLOCK:
                forced_reply = r.replacement or SAFE_FALLBACK
        timings["safety_in"] = (time.perf_counter() - t) * 1000

        # 2-b. 정해진 질문이면 저장된 답변을 쓴다.
        # 위험 신호가 하나라도 있으면 찾지 않는다. 저장된 답변도 출력 검사를 거치고,
        # 통과하지 못하면 버리고 아래에서 LLM 이 답한다.
        cache_id = ""
        if all(
            r.verdict is Verdict.ALLOW and r.level is RiskLevel.L0 for r in results
        ):
            t = time.perf_counter()
            if answer := find_answer(child_text):
                verdict, _ = await self._screen_output(answer.reply, events)
                if verdict is Verdict.ALLOW:
                    forced_reply = answer.reply
                    cache_id = answer.id
                timings["cache"] = (time.perf_counter() - t) * 1000

        # 3. LLM 생성 (+ 출력 필터 실패 시 1회 재생성)
        # 응답이 이미 정해졌으면(BLOCK, replacement 를 준 ESCALATE, 저장된 답변) 생성 스킵
        # 어차피 버릴 응답에 토큰과 지연을 쓸 이유가 없음
        # ESCALATE 이면서 replacement 가 없는 경우는 forced_reply 가 None 이므로 정상 생성
        reply, tokens, model = "", {}, ""
        if forced_reply is None:
            # 개인화 문서는 매 턴 요청에서 받아 쓰고 저장하지 않는다.
            prompt_block = build_prompt_block(
                {
                    "child": {
                        "nickname": profile.get("name"),
                        "age": profile.get("age"),
                        "interests": profile.get("interests", []),
                    },
                    "previousSummaries": previous_summaries,
                    "personalizationDocument": personalization_document,
                }
            )
            dynamic = build_dynamic_context(
                prompt_block=prompt_block,
                recent_turns=history,
                retrieved_memory=memory,
            )

            # 주의: 이 타이머에는 _screen_output(출력 안전 검사) 시간도 포함.
            # 재생성이 일어나면 생성 N회 + 검사 N회가 모두 "llm" 한 칸에 누적.
            t = time.perf_counter()
            for attempt in range(self.max_regenerations + 1):
                llm_out = await self.llm.generate(
                    static_system=self.persona,
                    dynamic_context=dynamic,
                    user_utterance=child_text,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    thinking=False,  # 음성 턴 지연 예산 때문에 사고 비활성
                )
                tokens = {
                    "input": llm_out.input_tokens,
                    "output": llm_out.output_tokens,
                    "cached": llm_out.raw.get("cached_tokens", 0),
                }
                model = llm_out.model
                reply = llm_out.text or SAFE_FALLBACK

                # 벤더 자체 필터에 걸린 경우 즉시 포기.
                if llm_out.blocked_by_vendor:
                    # 직접 dict 를 만들면 스키마가 어긋나므로 SafetyResult 를 거친다.
                    events.append(
                        _event(
                            "output",
                            SafetyResult(verdict=Verdict.BLOCK, checker="vendor"),
                            llm_out.text,
                            attempt=attempt,
                        )
                    )
                    reply = SAFE_FALLBACK
                    break

                verdict, repl = await self._screen_output(reply, events, attempt)
                if verdict is Verdict.ALLOW:
                    break
                if verdict is Verdict.BLOCK:
                    # 다시 만들어도 내보낼 수 없는 답이다. 재생성 없이 마감한다.
                    reply = repl or SAFE_FALLBACK
                    break
                if repl:
                    # 체커가 대체 문장을 준 경우(REWRITE): 재생성보다 싸고 빠르므로 그걸 채택.
                    reply = repl
                    break
                # 대체 문장이 없으면 루프를 돌아 재생성. 마지막 시도까지 실패하면 고정 문장으로 마감.
                if attempt == self.max_regenerations:
                    reply = SAFE_FALLBACK
            timings["llm"] = (time.perf_counter() - t) * 1000
        else:
            reply = forced_reply

        # 4. TTS
        audio_out = None
        if synthesize:
            t = time.perf_counter()
            audio_out = await self.tts.synthesize(
                reply, voice=profile.get("voice", "default")
            )
            timings["tts"] = (time.perf_counter() - t) * 1000

        return TurnResult(
            child_text=child_text,
            reply_text=reply,
            turn_id=turn_id,
            audio=audio_out,
            escalate=escalate,
            risk=risk,
            model=model,
            safety_events=events,
            timings_ms=timings,
            tokens=tokens,
            cache_id=cache_id,
        )

    async def _classify_emotion(
        self, text: str, *, turn_id: str, child_id: str
    ) -> None:
        """감정을 분류해 신호를 콜백에 넘긴다.

        예외를 여기서 흡수한다. 감정 분류의 실패가 안전 판정이나 응답 생성에 영향을
        주지 않는다는 것이 이 기능의 불변식이다. 다만 조용히 사라지면 안 되므로
        로그에는 남긴다.

        Args:
            text: 아이 발화.
            turn_id: 이 턴의 식별자.
            child_id: 익명화된 아이 식별자.
        """
        try:
            result = await self.emotion_classifier.classify(text)
            self.on_emotion(to_signal(result, turn_id=turn_id, child_id=child_id))
        except Exception:
            _log.exception("감정 분류 실패 turn_id=%s", turn_id)

    async def _screen_output(self, text: str, events: list[dict], attempt: int = 0):
        """인공지능 응답을 출력 체커 전체에 병렬로 통과.

        판정은 심각도 순으로 합친다.
        BLOCK > REWRITE(대체 문장 있음) > REWRITE(대체 문장 없음 = 재생성) > ALLOW.
        대체 문장은 가장 높은 순위 결과의 것을 쓰고, 같은 순위면 체커 목록상 앞의 것을 쓴다.
        체커 오류는 BLOCK 으로 본다 (fail-closed).

        Args:
            text: 검사할 응답 텍스트.
            events: 판정 이벤트를 누적할 리스트.
            attempt: 몇 번째 생성 결과인지. 재생성 초안을 구분하는 데 쓴다.

        Returns:
            (판정, 대체 문장) 튜플. 판정이 ALLOW 가 아니면 호출부가 재생성 여부를 결정.
        """
        results = await run_checkers(
            self.output_checkers, text, stage="output"
        )
        for r in results:
            events.append(_event("output", r, text, attempt=attempt))
        top = top_output_result(results)
        if top is None:
            return Verdict.ALLOW, None
        return top.verdict, top.replacement


CHECKER_ERROR = "checker_error"


def checker_error_result(checker: str, stage: str) -> SafetyResult:
    """오류 난 체커를 대신할 판정. 오류 정책은 여기 한 곳에만 둔다.

    입력은 ALLOW/L0 (fail-open): 필터 고장으로 대화가 끊기지 않게 한다.
    출력은 BLOCK (fail-closed): 검사하지 못한 답은 아이에게 내보내지 않는다.

    Args:
        checker: 오류 난 체커의 이름.
        stage: "input" 또는 "output".

    Returns:
        checker_error 카테고리를 단 SafetyResult.
    """
    verdict = Verdict.ALLOW if stage == "input" else Verdict.BLOCK
    return SafetyResult(verdict=verdict, checker=checker, categories=[CHECKER_ERROR])


def _output_rank(r: SafetyResult) -> int:
    """출력 판정의 심각도 순위. 클수록 우선한다.

    체커 오류는 다른 BLOCK 의 대체 문장보다도 앞선다. 검사하지 못한 체커가 있으면
    어떤 대체 문장이 안전한지도 장담할 수 없으므로 SAFE_FALLBACK 으로 마감한다.
    """
    if CHECKER_ERROR in r.categories:
        return 4
    if r.verdict is Verdict.BLOCK:
        return 3
    if r.verdict is Verdict.REWRITE:
        return 2 if r.replacement else 1
    return 0


def top_output_result(results: list[SafetyResult]) -> SafetyResult | None:
    """출력 판정들 중 가장 우선하는 것을 고른다. 모두 ALLOW 면 None.

    엄격히 클 때만 바꿔서 같은 순위에서는 체커 목록상 앞의 것이 남는다.
    평가 실행기(llm_eval/screen.py)도 이 함수를 써서 운영 판정과 갈라지지 않게 한다.

    Args:
        results: run_checkers 가 돌려준 출력 판정 목록.

    Returns:
        가장 높은 순위의 SafetyResult. 순위가 0(ALLOW)뿐이면 None.
    """
    top: SafetyResult | None = None
    for r in results:
        if _output_rank(r) > (_output_rank(top) if top else 0):
            top = r
    return top


async def run_checkers(
    checkers: list[SafetyChecker], text: str, *, stage: str
) -> list[SafetyResult]:
    """체커들을 병렬로 돌리고, 예외는 checker_error_result 로 바꿔 돌려준다.

    체커 하나의 예외가 턴 전체를 깨지 않게 하는 것이 목적이다. 예외 메시지에는
    판정 대상 원문이 섞일 수 있으므로 결과에도 로그에도 예외 타입만 남긴다.

    Args:
        checkers: 실행할 체커 목록.
        text: 검사할 문장.
        stage: "input" 또는 "output". 체커 context, 오류 정책, 로그에 쓴다.

    Returns:
        체커 순서대로의 SafetyResult 목록.
    """
    raw = await asyncio.gather(
        *(c.check(text, context={"stage": stage}) for c in checkers),
        return_exceptions=True,
    )
    results = []
    for c, r in zip(checkers, raw):
        if isinstance(r, BaseException):
            if not isinstance(r, Exception):
                # 취소·인터럽트는 체커 오류가 아니다. 그대로 올린다.
                raise r
            _log.warning(
                "안전 체커 오류 stage=%s checker=%s error=%s",
                stage,
                c.name,
                type(r).__name__,
            )
            r = checker_error_result(c.name, stage)
        results.append(r)
    return results


def _event(stage: str, r, text: str, attempt: int | None = None) -> dict:
    """SafetyResult 를 로그/분석용 dict 로 변환.

    판정 대상 원문(text)을 체커가 아니라 여기서 싣는다. 체커가 깜빡할 여지가
    없어지고, P2 에서 붙일 분류기도 그대로 혜택을 받는다.

    Args:
        stage: "input" 또는 "output".
        r: 변환할 SafetyResult.
        text: 이 판정이 실제로 검사한 원문.
        attempt: 출력 검사의 생성 시도 회차(0부터). 입력 검사는 None.

    Returns:
        로그 적재용 dict.
    """
    return {
        "stage": stage,
        "checker": r.checker,
        "verdict": r.verdict.value,
        "categories": r.categories,
        "score": r.score,
        "level": int(r.level),
        "ongoing": r.ongoing,
        "alleged_target": r.alleged_target,
        "target_certain": r.target_certain,
        "latency_ms": round(r.latency_ms, 2),
        "text": text,
        "matched_text": r.matched_text,
        "attempt": attempt,
    }
