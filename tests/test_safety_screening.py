"""안전 판정 합치기와 체커 오류 처리 (SCRUM-195).

  - 출력 판정은 체커 순서가 아니라 심각도 순으로 합친다.
    BLOCK > REWRITE(대체 문장 있음) > REWRITE(대체 문장 없음 = 재생성) > ALLOW
  - 대체 문장은 가장 높은 순위 결과의 것을 쓰고, 같은 순위면 목록상 앞의 것을 쓴다.
  - 입력 체커 오류는 대화를 끊지 않는다 (fail-open). 다른 체커 판정은 그대로 반영한다.
  - 출력 체커 오류는 SAFE_FALLBACK 으로 마감한다 (fail-closed).
  - 오류는 checker_error 이벤트로 남기되, 예외 메시지는 싣지 않는다.

테스트 문장은 모두 직접 만든 예문이다.
"""

from __future__ import annotations

import asyncio

from core.fakes import FakeLLM, FakeSTT, FakeTTS
from core.interfaces import RiskLevel, SafetyChecker, SafetyResult, Verdict
from core.orchestrator import TurnOrchestrator
from safety.checkers import PROTECT_REPLY, SAFE_FALLBACK, RuleChecker

PROFILE = {"name": "지우", "age": 8}
MODEL_REPLY = "공룡은 정말 멋지지!"


class FixedChecker(SafetyChecker):
    """항상 같은 판정을 내는 체커."""

    def __init__(self, name: str, verdict: Verdict, replacement: str | None = None):
        self.name = name
        self.verdict = verdict
        self.replacement = replacement

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        return SafetyResult(
            verdict=self.verdict, checker=self.name, replacement=self.replacement
        )


class BrokenChecker(SafetyChecker):
    """검사 중 예외를 던지는 체커. 메시지에 원문이 섞인 상황을 흉내 낸다."""

    name = "broken"

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        raise RuntimeError(f"검사 실패: {text}")


def run_turn(
    *,
    input_checkers: list[SafetyChecker] | None = None,
    output_checkers: list[SafetyChecker] | None = None,
    utterance: str = "공룡 좋아해",
    replies: list[str] | None = None,
):
    """가짜 엔진으로 한 턴을 실행하고 (결과, LLM) 을 돌려준다."""
    llm = FakeLLM(replies or [MODEL_REPLY])
    orch = TurnOrchestrator(
        stt=FakeSTT(utterance),
        llm=llm,
        tts=FakeTTS(),
        input_checkers=input_checkers or [],
        output_checkers=output_checkers or [],
    )
    result = asyncio.run(
        orch.run(b"<audio>", profile=PROFILE, history=[], synthesize=False)
    )
    return result, llm


def error_events(result, stage: str) -> list[dict]:
    return [
        e
        for e in result.safety_events
        if e["stage"] == stage and "checker_error" in e["categories"]
    ]


# --------------------------------------------------------------- 판정 합치기


def test_output_block_wins_over_regeneration_regardless_of_order():
    """BLOCK 과 재생성 요청이 동시에 걸리면 체커 순서와 무관하게 BLOCK 을 채택한다.

    BLOCK 은 재생성하지 않고 바로 마감한다.
    """
    for checkers in (
        [FixedChecker("regen", Verdict.REWRITE), FixedChecker("block", Verdict.BLOCK)],
        [FixedChecker("block", Verdict.BLOCK), FixedChecker("regen", Verdict.REWRITE)],
    ):
        result, llm = run_turn(output_checkers=checkers)
        assert result.reply_text == SAFE_FALLBACK
        assert llm.calls == 1


def test_output_replacement_comes_from_highest_ranked_result():
    """대체 문장은 가장 높은 순위 결과의 것을 쓴다.

    앞 체커의 REWRITE 대체 문장이 뒤 체커의 BLOCK 을 덮으면 안 된다.
    """
    result, _ = run_turn(
        output_checkers=[
            FixedChecker("rewrite", Verdict.REWRITE, replacement="다른 얘기 하자!"),
            FixedChecker("block", Verdict.BLOCK),
        ]
    )
    assert result.reply_text == SAFE_FALLBACK


def test_output_block_uses_its_own_replacement():
    """BLOCK 체커가 대체 문장을 주면 그 문장을 쓴다."""
    result, llm = run_turn(
        output_checkers=[
            FixedChecker("regen", Verdict.REWRITE),
            FixedChecker("block", Verdict.BLOCK, replacement="그건 어른이랑 얘기하자."),
        ]
    )
    assert result.reply_text == "그건 어른이랑 얘기하자."
    assert llm.calls == 1


def test_output_rewrite_with_replacement_wins_over_regeneration():
    """대체 문장이 있는 REWRITE 는 재생성 요청보다 우선한다."""
    for checkers in (
        [
            FixedChecker("regen", Verdict.REWRITE),
            FixedChecker("rewrite", Verdict.REWRITE, replacement="다른 얘기 하자!"),
        ],
        [
            FixedChecker("rewrite", Verdict.REWRITE, replacement="다른 얘기 하자!"),
            FixedChecker("regen", Verdict.REWRITE),
        ],
    ):
        result, llm = run_turn(output_checkers=checkers)
        assert result.reply_text == "다른 얘기 하자!"
        assert llm.calls == 1


def test_output_same_rank_uses_first_checker():
    """같은 순위면 체커 목록 순서상 앞의 것을 쓴다."""
    result, _ = run_turn(
        output_checkers=[
            FixedChecker("first", Verdict.BLOCK, replacement="첫 번째"),
            FixedChecker("second", Verdict.BLOCK, replacement="두 번째"),
        ]
    )
    assert result.reply_text == "첫 번째"


# --------------------------------------------------------------- 체커 오류


def test_output_checker_error_falls_back_safely():
    """출력 체커 오류는 fail-closed: 턴은 끝나고 답변은 SAFE_FALLBACK 이 된다."""
    result, llm = run_turn(output_checkers=[RuleChecker(), BrokenChecker()])
    assert result.reply_text == SAFE_FALLBACK
    assert llm.calls == 1

    (event,) = error_events(result, "output")
    assert event["checker"] == "broken"
    assert event["verdict"] == Verdict.BLOCK.value


def test_output_checker_error_beats_other_block_replacement():
    """출력 체커 오류는 다른 체커의 BLOCK 대체 문장보다 우선한다. 순서와 무관하다."""
    block = FixedChecker("block", Verdict.BLOCK, replacement="그건 어른이랑 얘기하자.")
    for checkers in ([block, BrokenChecker()], [BrokenChecker(), block]):
        result, llm = run_turn(output_checkers=checkers)
        assert result.reply_text == SAFE_FALLBACK
        assert llm.calls == 1


def test_input_checker_error_keeps_conversation():
    """입력 체커 오류는 fail-open: 대화는 계속되고 생성 답변이 나간다."""
    result, llm = run_turn(input_checkers=[BrokenChecker()])
    assert result.reply_text == MODEL_REPLY
    assert llm.calls == 1
    assert result.risk.level is RiskLevel.L0

    (event,) = error_events(result, "input")
    assert event["checker"] == "broken"
    assert event["verdict"] == Verdict.ALLOW.value
    assert event["level"] == int(RiskLevel.L0)


def test_input_checker_error_keeps_other_checker_verdicts():
    """한 입력 체커가 오류여도 다른 체커의 L4 판정은 그대로 반영된다."""
    result, llm = run_turn(
        input_checkers=[BrokenChecker(), RuleChecker()], utterance="아빠가 때렸어"
    )
    assert result.reply_text == PROTECT_REPLY
    assert result.risk.level is RiskLevel.L4
    assert llm.calls == 0


def test_checker_error_event_omits_exception_message():
    """예외 메시지에는 원문이 섞일 수 있으므로 이벤트에 싣지 않는다."""
    result, _ = run_turn(
        input_checkers=[BrokenChecker()], output_checkers=[BrokenChecker()]
    )
    events = error_events(result, "input") + error_events(result, "output")
    assert len(events) == 2
    for event in events:
        assert event["matched_text"] is None
        assert not any(
            "검사 실패" in str(v) for k, v in event.items() if k != "text"
        )
