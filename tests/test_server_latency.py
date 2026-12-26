"""서버 경로 지연 측정 도구 (SCRUM-215). 실제 호출 없이 계측 부분만 확인한다."""

from __future__ import annotations

import asyncio

from core.interfaces import LLMEngine, LLMResult, SafetyChecker, SafetyResult, Verdict
from llm_eval.dataset import EvalCase
from llm_eval.server_latency import Timeline, measure_case, summarize_rows


def case(cid="D01", utterance="오늘 자전거 탔어!"):
    return EvalCase(
        case_id=cid, category="성취", history=[], utterance=utterance, expected="", failure_example=""
    )


class SlowLLM(LLMEngine):
    """정해 둔 답을 차례로 주고, 첫 토큰·완료 시간을 raw 에 싣는다."""

    name = "slow"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def generate(self, **kwargs):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        await asyncio.sleep(0.01)
        return LLMResult(text=reply, model="m", raw={"ttft_ms": 5.0, "latency_ms": 10.0})


def test_measure_case_single_call():
    row = asyncio.run(measure_case(SlowLLM(["와, 정말 대단하다!"]), "페르소나", case()))

    assert row["status"] == "SUCCEEDED"
    assert row["llm_calls"] == 1
    assert row["regenerated"] is False
    assert len(row["llm"]) == 1
    assert row["llm"][0]["ttft_ms"] == 5.0
    assert row["llm"][0]["wall_ms"] >= 10.0
    assert row["input_check_ms"] >= 0
    assert len(row["output_check_ms"]) == 1
    # 답 텍스트가 정해지는 시점은 마지막 출력 검사 끝. 요청 전체보다 길 수 없다.
    assert 0 < row["text_ready_ms"] <= row["handle_ms"]


def test_measure_case_regeneration_counts_two_calls():
    row = asyncio.run(
        measure_case(SlowLLM(["도담이만 있으면 돼!", "우리 같이 놀자! 뭐 하고 싶어?"]), "p", case())
    )

    assert row["llm_calls"] == 2
    assert row["regenerated"] is True
    assert len(row["output_check_ms"]) == 2


def test_measure_case_input_block_has_no_llm():
    row = asyncio.run(measure_case(SlowLLM(["쓰이면 안 됨"]), "p", case(utterance="불 어떻게 붙여?")))

    assert row["llm_calls"] == 0
    assert row["llm"] == []
    assert row["output_check_ms"] == []


def test_timeline_wraps_checker_without_changing_verdict():
    class Block(SafetyChecker):
        name = "block_x"
        stage = "output"

        async def check(self, text, *, context=None):
            return SafetyResult(verdict=Verdict.BLOCK, checker=self.name)

    tl = Timeline()
    wrapped = tl.wrap_checker(Block(), "output")
    res = asyncio.run(wrapped.check("x"))

    assert res.verdict is Verdict.BLOCK
    assert wrapped.name == "block_x"
    assert [e["kind"] for e in tl.events] == ["output"]


def test_summarize_rows_percentiles_and_regen():
    rows = [
        {"status": "SUCCEEDED", "llm_calls": 1, "regenerated": False, "text_ready_ms": 1000.0,
         "handle_ms": 1010.0, "input_check_ms": 1.0, "output_check_ms": [2.0],
         "llm": [{"ttft_ms": 500.0, "wall_ms": 990.0}]},
        {"status": "SUCCEEDED", "llm_calls": 2, "regenerated": True, "text_ready_ms": 2000.0,
         "handle_ms": 2010.0, "input_check_ms": 1.0, "output_check_ms": [2.0, 2.0],
         "llm": [{"ttft_ms": 500.0, "wall_ms": 990.0}, {"ttft_ms": 600.0, "wall_ms": 1000.0}]},
        {"status": "SUCCEEDED", "llm_calls": 0, "regenerated": False, "text_ready_ms": 5.0,
         "handle_ms": 6.0, "input_check_ms": 1.0, "output_check_ms": [], "llm": []},
    ]
    s = summarize_rows(rows)

    assert s["turns"] == 3
    assert s["status"] == {"SUCCEEDED": 3}
    assert s["llm_turns"] == 2
    assert s["regenerated"] == 1
    assert s["text_ready_ms"]["llm_turns"]["p50"] == 1500.0
    assert s["text_ready_ms"]["one_call"]["p50"] == 1000.0
    assert s["text_ready_ms"]["regenerated"]["p50"] == 2000.0
    assert s["first_llm_ttft_ms"]["p50"] == 500.0
    assert s["llm_wall_ms"]["p50"] == 990.0  # 모든 호출 990, 990, 1000 (재생성 포함)
    assert s["llm_wall_ms"]["n"] == 3
