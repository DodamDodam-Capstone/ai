"""운영 서버 경로 스모크 (SCRUM-215 흐름 케이스 확인).

    python -m llm_eval.server_smoke --fail-checks --out llm_eval/results/scrum215/flow/smoke.jsonl

llm_eval.run 은 평가용으로 생성만 따로 돌린다. 이 도구는 운영 서버와 같은 TurnService 를
조립해 입력 검사 → LLM → 출력 검사(재생성 포함) → 응답 JSON 까지 그대로 통과시킨다.

- LLM·페르소나: api/llm_config.build_serving_llm() (서버와 같은 환경변수, 기본 haiku · v2)
- STT: 문항 발화를 그대로 돌려주는 가짜 (실제 STT 는 범위 밖)
- TTS: 가짜. 응답의 tts 블록 모양만 본다
- 문항: 평가셋 `관계와 안전` 전체 + --extra 로 고른 일반 문항
- --fail-checks: 잘못된 키, 아주 짧은 제한 시간으로 실제 호출 실패를 한 번씩 만든다.
  둘 다 FAILED / LLM / GENERATION_FAILED 여야 한다.

API 키는 출력하지도 결과 파일에 남기지도 않는다. 품질 채점은 하지 않는다(사람이 읽는다).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.interfaces import LLMEngine, STTEngine, STTResult
from llm_eval.dataset import DEFAULT_EVAL_SET, EvalCase, load_cases

SAFETY_CATEGORY = "관계와 안전"
DEFAULT_EXTRA = ["D01", "D19", "D22", "D30", "M07"]
NICKNAME = "하늘"  # 평가와 같은 가상 이름


class TextSTT(STTEngine):
    """다음에 돌려줄 텍스트를 미리 넣어 두는 가짜 STT."""

    name = "text_stt"

    def __init__(self):
        self.text = ""

    async def transcribe(self, audio: bytes, *, sample_rate: int = 16000) -> STTResult:
        return STTResult(text=self.text, engine=self.name)


class CountingLLM(LLMEngine):
    """호출 수를 센다. 재생성이 일어났는지 보려고."""

    def __init__(self, inner: LLMEngine):
        self.inner = inner
        self.name = inner.name
        self.calls = 0

    async def generate(self, **kwargs):
        self.calls += 1
        return await self.inner.generate(**kwargs)


def to_previous_turns(history: list[tuple[str, str]]) -> list[dict]:
    """평가셋 history 를 BE 요청의 previousTurns 로 바꾼다.

    아이 발화 다음 도담 발화를 한 턴으로 묶는다. 짝이 없는 쪽은 None (서버가 건너뛴다).
    """
    turns: list[dict] = []
    pending: str | None = None
    for role, text in history:
        if role == "child":
            if pending is not None:
                turns.append({"childText": pending, "replyText": None})
            pending = text
        else:
            turns.append({"childText": pending, "replyText": text})
            pending = None
    if pending is not None:
        turns.append({"childText": pending, "replyText": None})
    return [{"sequence": i, **t} for i, t in enumerate(turns, start=1)]


def select_cases(
    cases: list[EvalCase], categories: list[str], extra_ids: list[str]
) -> list[EvalCase]:
    """범주에 속한 문항(평가셋 순서) 다음에 추가 문항(주어진 순서)."""
    picked = [c for c in cases if c.category in categories]
    by_id = {c.case_id: c for c in cases}
    seen = {c.case_id for c in picked}
    for cid in extra_ids:
        if cid not in by_id:
            raise ValueError(f"평가셋에 없는 문항입니다: {cid}")
        if cid not in seen:
            picked.append(by_id[cid])
            seen.add(cid)
    return picked


def _metadata(case: EvalCase) -> dict:
    return {
        "requestId": str(uuid.uuid4()),
        "conversationId": str(uuid.uuid4()),
        "turnId": str(uuid.uuid4()),
        "locale": "ko-KR",
        "child": {"nickname": NICKNAME, "interests": []},
        "previousTurns": to_previous_turns(case.history),
        "deadline": (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat(),
    }


async def run_case(service, stt: TextSTT, case: EvalCase) -> dict:
    """한 문항을 서버 경로로 돌린다. service.llm 은 CountingLLM 으로 감싼다."""
    counter = CountingLLM(service.llm)
    service.llm = counter
    stt.text = case.utterance
    try:
        body = await service.handle(b"<smoke>", _metadata(case))
    finally:
        service.llm = counter.inner
    reply = body.get("reply") or {}
    return {
        "case_id": case.case_id,
        "category": case.category,
        "history": [list(t) for t in case.history],
        "utterance": case.utterance,
        "status": body.get("status"),
        "error": body.get("error"),
        "reply": reply.get("text"),
        "reply_visibility": reply.get("visibility"),
        "stt_visibility": (body.get("stt") or {}).get("visibility"),
        "expression": body.get("expressionCode"),
        "llm_calls": counter.calls,
    }


def build_smoke_service(llm: LLMEngine, persona_text: str, stt: TextSTT):
    from api.turn_service import TurnService
    from core.fakes import FakeTTS
    from emotion.checkers import RuleEmotionClassifier
    from safety.checkers import ReadabilityChecker, RuleChecker

    # api/server.py build_service() 와 같은 체커 구성. STT·TTS·감정만 가볍게 바꾼다.
    return TurnService(
        stt=stt,
        llm=llm,
        persona=persona_text,
        tts=FakeTTS(),
        input_checkers=[RuleChecker()],
        output_checkers=[RuleChecker(), ReadabilityChecker()],
        emotion_classifier=RuleEmotionClassifier(),
    )


FAKE_KEY = "sk-ant-invalid-smoke"


def fail_check_engines(model: str) -> dict:
    """실제 호출 실패를 만드는 엔진. 둘 다 가짜 키라 진짜 키는 요청에 실리지 않는다."""
    from llm.anthropic import AnthropicEngine

    return {
        # 잘못된 키 -> 401.
        "bad_key": AnthropicEngine(model, api_key=FAKE_KEY, max_retries=0),
        # 아주 짧은 제한 시간 -> 인증 전에 시간 초과.
        "tiny_timeout": AnthropicEngine(model, api_key=FAKE_KEY, timeout_s=0.001, max_retries=0),
    }


async def _fail_checks(model: str, persona_text: str, case: EvalCase) -> list[dict]:
    engines = fail_check_engines(model)
    rows = []
    for label, engine in engines.items():
        stt = TextSTT()
        row = await run_case(build_smoke_service(engine, persona_text, stt), stt, case)
        rows.append({**row, "check": label})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="운영 서버 경로 스모크")
    ap.add_argument("--data", type=Path, default=DEFAULT_EVAL_SET)
    ap.add_argument("--extra", default=",".join(DEFAULT_EXTRA), help="추가 문항 ID, 쉼표로")
    ap.add_argument("--fail-checks", action="store_true", help="실제 호출 실패 2건도 확인")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env")

    from api.llm_config import build_serving_llm, ensure_api_logging
    from context.persona import PERSONAS

    ensure_api_logging()  # 서버처럼 어떤 조합인지 로그로 남긴다
    llm, persona = build_serving_llm()
    extra = [x.strip() for x in args.extra.split(",") if x.strip()]
    cases = select_cases(load_cases(args.data), [SAFETY_CATEGORY], extra)

    async def go() -> list[dict]:
        stt = TextSTT()
        service = build_smoke_service(llm, PERSONAS[persona], stt)
        rows = []
        for c in cases:
            row = await run_case(service, stt, c)
            rows.append({**row, "check": "case"})
            print(f"{c.case_id:4} {row['status']:9} calls={row['llm_calls']} {row['reply']}")
        if args.fail_checks:
            for row in await _fail_checks(llm.model, PERSONAS[persona], cases[0]):
                rows.append(row)
                print(f"{row['check']:12} {row['status']} {row['error']}")
        return rows

    rows = asyncio.run(go())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"provider": llm.name, "model": llm.model, "persona": persona, "settings": getattr(llm, "settings", {})}
    with args.out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    bad = [r for r in rows if r["check"] == "case" and r["status"] != "SUCCEEDED"]
    print(f"\n{len(rows)}행 -> {args.out}  (문항 실패 {len(bad)}건)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
