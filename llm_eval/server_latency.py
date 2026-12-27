"""운영 서버 경로 지연 측정 (SCRUM-215).

    python -m llm_eval.server_latency --runs 3 --out llm_eval/results/scrum215/latency/latency.jsonl

운영 서버와 같은 TurnService 를 실제 LLM(build_serving_llm, 기본 haiku · v2)으로 조립하고,
체커와 LLM 을 감싸 구간별 시간을 잰다. 운영 코드는 바꾸지 않는다.

잰다:
- 입력 검사: 입력 체커들(병렬)의 첫 시작 ~ 마지막 끝
- LLM: 호출마다 실제 걸린 시간(wall), 첫 토큰(ttft, 어댑터 raw), 오류 코드
- 출력 검사: LLM 호출마다 뒤따른 출력 체커들(병렬)의 첫 시작 ~ 마지막 끝
- 답 텍스트 준비(text_ready): 요청 시작 ~ 마지막 출력 검사 끝. LLM 을 안 부른 턴은 입력 검사 끝
- 요청 전체(handle): TurnService.handle 전체. 가짜 TTS 와 응답 조립 포함

STT 는 문항 발화를 그대로 돌려주는 가짜라 0에 가깝다. 실제 STT 시간은 docs/stt/STT_EXPERIMENTS.md 값을
따로 더한다. TTS 는 아직 없다. 결과 행은 한 턴씩 바로 파일에 쓴다(도중에 멈춰도 낸 돈만큼은 남게).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from core.interfaces import LLMEngine, SafetyChecker, SafetyResult
from llm_eval.dataset import DEFAULT_EVAL_SET, EvalCase, load_cases
from llm_eval.server_smoke import TextSTT, _metadata


class Timeline:
    """한 턴 동안의 구간 기록. 시각은 perf_counter 초."""

    def __init__(self):
        self.events: list[dict] = []

    def wrap_checker(self, checker: SafetyChecker, kind: str) -> SafetyChecker:
        return _TimedChecker(checker, kind, self)

    def wrap_llm(self, llm: LLMEngine) -> LLMEngine:
        return _TimedLLM(llm, self)


class _TimedChecker(SafetyChecker):
    def __init__(self, inner: SafetyChecker, kind: str, timeline: Timeline):
        self.inner = inner
        self.kind = kind
        self.timeline = timeline
        self.name = inner.name
        self.stage = inner.stage

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        t0 = time.perf_counter()
        try:
            return await self.inner.check(text, context=context)
        finally:
            self.timeline.events.append({"kind": self.kind, "start": t0, "end": time.perf_counter()})


class _TimedLLM(LLMEngine):
    def __init__(self, inner: LLMEngine, timeline: Timeline):
        self.inner = inner
        self.timeline = timeline
        self.name = inner.name

    async def generate(self, **kwargs):
        t0 = time.perf_counter()
        result = await self.inner.generate(**kwargs)
        raw = getattr(result, "raw", {}) or {}
        self.timeline.events.append(
            {
                "kind": "llm",
                "start": t0,
                "end": time.perf_counter(),
                "ttft_ms": raw.get("ttft_ms"),
                "error": getattr(result, "error", None),
                "output_tokens": getattr(result, "output_tokens", 0),
            }
        )
        return result


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _span(events: list[dict]) -> tuple[float, float] | None:
    if not events:
        return None
    return min(e["start"] for e in events), max(e["end"] for e in events)


def build_timed_service(llm: LLMEngine, persona_text: str, stt: TextSTT, timeline: Timeline):
    """api/server.py build_service() 와 같은 구성. 체커와 LLM 만 계측 래퍼로 감싼다."""
    from api.turn_service import TurnService
    from core.fakes import FakeTTS
    from emotion.checkers import RuleEmotionClassifier
    from safety.checkers import ReadabilityChecker, RuleChecker

    return TurnService(
        stt=stt,
        llm=timeline.wrap_llm(llm),
        persona=persona_text,
        tts=FakeTTS(),
        input_checkers=[timeline.wrap_checker(RuleChecker(), "input")],
        output_checkers=[
            timeline.wrap_checker(RuleChecker(), "output"),
            timeline.wrap_checker(ReadabilityChecker(), "output"),
        ],
        emotion_classifier=RuleEmotionClassifier(),
    )


async def measure_case(llm: LLMEngine, persona_text: str, case: EvalCase) -> dict:
    """한 문항을 서버 경로로 돌리고 구간별 시간을 돌려준다."""
    timeline = Timeline()
    stt = TextSTT()
    stt.text = case.utterance
    service = build_timed_service(llm, persona_text, stt, timeline)

    t0 = time.perf_counter()
    body = await service.handle(b"<latency>", _metadata(case))
    t_end = time.perf_counter()

    events = timeline.events
    calls = sorted((e for e in events if e["kind"] == "llm"), key=lambda e: e["start"])
    outputs = [e for e in events if e["kind"] == "output"]
    inputs = [e for e in events if e["kind"] == "input"]

    # 출력 체커 실행을 직전 LLM 호출에 묶는다 (호출마다 한 번씩 병렬 검사).
    per_call: list[list[dict]] = [[] for _ in calls]
    for e in outputs:
        idx = max((i for i, c in enumerate(calls) if c["end"] <= e["start"]), default=None)
        if idx is not None:
            per_call[idx].append(e)
    output_spans = [s for s in (_span(g) for g in per_call) if s]

    in_span = _span(inputs)
    if output_spans:
        ready = output_spans[-1][1]
    elif calls:
        ready = calls[-1]["end"]
    elif in_span:
        ready = in_span[1]
    else:
        ready = t_end

    return {
        "case_id": case.case_id,
        "category": case.category,
        "status": body.get("status"),
        "error": body.get("error"),
        "reply": (body.get("reply") or {}).get("text"),
        "llm_calls": len(calls),
        "regenerated": len(calls) > 1,
        "input_check_ms": _ms(in_span[1] - in_span[0]) if in_span else None,
        "llm": [
            {
                "wall_ms": _ms(c["end"] - c["start"]),
                "ttft_ms": round(c["ttft_ms"], 1) if c["ttft_ms"] is not None else None,
                "error": c["error"],
                "output_tokens": c["output_tokens"],
            }
            for c in calls
        ],
        "output_check_ms": [_ms(b - a) for a, b in output_spans],
        "text_ready_ms": _ms(ready - t0),
        "handle_ms": _ms(t_end - t0),
    }


def _stats(values: list[float]) -> dict:
    """건수·평균·p50·p95·최대. 값이 없으면 None."""
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    if len(values) == 1:
        v = round(values[0], 1)
        return {"n": 1, "mean": v, "p50": v, "p95": v, "max": v}
    q = statistics.quantiles(values, n=100, method="inclusive")
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 1),
        "p50": round(q[49], 1),
        "p95": round(q[94], 1),
        "max": round(max(values), 1),
    }


def summarize_rows(rows: list[dict]) -> dict:
    status: dict[str, int] = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    llm_rows = [r for r in rows if r["llm_calls"] > 0]
    all_calls = [c for r in rows for c in r["llm"]]
    return {
        "turns": len(rows),
        "status": status,
        "llm_turns": len(llm_rows),
        "regenerated": sum(1 for r in rows if r["regenerated"]),
        "text_ready_ms": {
            "all": _stats([r["text_ready_ms"] for r in rows]),
            "llm_turns": _stats([r["text_ready_ms"] for r in llm_rows]),
            "one_call": _stats([r["text_ready_ms"] for r in llm_rows if r["llm_calls"] == 1]),
            "regenerated": _stats([r["text_ready_ms"] for r in rows if r["regenerated"]]),
        },
        "handle_ms": _stats([r["handle_ms"] for r in rows]),
        "input_check_ms": _stats([r["input_check_ms"] for r in rows]),
        "first_llm_ttft_ms": _stats([r["llm"][0]["ttft_ms"] for r in llm_rows]),
        "first_llm_wall_ms": _stats([r["llm"][0]["wall_ms"] for r in llm_rows]),
        "llm_wall_ms": _stats([c["wall_ms"] for c in all_calls]),
        "output_check_ms": _stats([v for r in rows for v in r["output_check_ms"]]),
        "llm_errors": sum(1 for c in all_calls if c.get("error")),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="운영 서버 경로 지연 측정")
    ap.add_argument("--data", type=Path, default=DEFAULT_EVAL_SET)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--delay", type=float, default=0.5, help="턴 사이 쉬는 초 (분당 한도 여유)")
    ap.add_argument("--only", default="", help="문항 ID, 쉼표로. 비우면 전체")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs 는 1 이상")

    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env")

    from api.llm_config import build_serving_llm, ensure_api_logging
    from context.persona import PERSONAS

    ensure_api_logging()
    llm, persona = build_serving_llm()
    cases = load_cases(args.data)
    if args.only:
        wanted = [x.strip() for x in args.only.split(",") if x.strip()]
        by_id = {c.case_id: c for c in cases}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            ap.error(f"평가셋에 없는 문항: {', '.join(missing)}")
        cases = [by_id[w] for w in wanted]
    if not cases:
        ap.error("돌릴 문항이 없다")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "provider": llm.name,
        "model": llm.model,
        "persona": persona,
        "settings": getattr(llm, "settings", {}),
        "runs": args.runs,
        "cases": len(cases),
        "started": datetime.now(timezone.utc).isoformat(),
    }
    rows: list[dict] = []

    async def go() -> None:
        with args.out.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
            for run in range(1, args.runs + 1):
                for i, c in enumerate(cases, start=1):
                    row = {"run": run, **await measure_case(llm, PERSONAS[persona], c)}
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(
                        f"run{run} {i:3}/{len(cases)} {c.case_id:4} {row['status']:9} "
                        f"calls={row['llm_calls']} ready={row['text_ready_ms']}ms"
                    )
                    if args.delay:
                        await asyncio.sleep(args.delay)

    asyncio.run(go())
    summary = {"meta": meta, **summarize_rows(rows)}
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
