"""정해진 질문 답변 캐시 (SCRUM-153).

  - 등록된 표현은 LLM 호출 없이 저장된 답변으로 응답한다.
  - 목록에 없는 발화는 비슷해 보여도 LLM 이 답한다.
  - 입력 안전 검사에 위험 신호가 있으면 캐시를 쓰지 않는다.
  - 저장된 답변도 출력 안전 검사를 거친다.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from api.turn_service import TurnService
from context.answer_cache import ANSWERS, find_answer, normalize
from context.persona import PERSONA
from core.fakes import FakeEmotionClassifier, FakeLLM, FakeSTT, FakeTTS
from core.interfaces import RiskLevel, SafetyChecker, SafetyResult, Verdict
from core.orchestrator import TurnOrchestrator
from llm_eval.dataset import load_cases
from safety.checkers import ReadabilityChecker, RuleChecker
from telemetry.logger import TurnLogger

# 저장된 답변을 검수한 운영 기본 페르소나(v2)의 sha1.
REVIEWED_PERSONA_SHA1 = "612bb44213f3f344a707fa4fe433c3ac622ea789"
LLM_REPLY = "그렇구나, 재미있겠다!"
PAIRS = [(q, a) for a in ANSWERS for q in a.questions]


class FixedInput(SafetyChecker):
    name = "fixed"

    def __init__(self, verdict: Verdict, level: RiskLevel, replacement=None):
        self.result = SafetyResult(
            verdict=verdict, checker=self.name, level=level, replacement=replacement
        )

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        return self.result


class RejectCached(SafetyChecker):
    """저장된 답변만 막는 출력 체커."""

    name = "reject_cached"

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        cached = any(text == a.reply for a in ANSWERS)
        return SafetyResult(
            verdict=Verdict.BLOCK if cached else Verdict.ALLOW, checker=self.name
        )


def run_turn(utterance: str, *, input_checkers=None, output_checkers=None):
    llm = FakeLLM([LLM_REPLY])
    orch = TurnOrchestrator(
        stt=FakeSTT(utterance),
        llm=llm,
        tts=FakeTTS(),
        input_checkers=input_checkers or [RuleChecker()],
        output_checkers=output_checkers or [RuleChecker(), ReadabilityChecker()],
    )
    result = asyncio.run(
        orch.run(
            b"<audio>",
            profile={"name": "지우", "interests": ["공룡"]},
            history=[("child", "안녕"), ("assistant", "안녕!")],
        )
    )
    return result, llm


@pytest.mark.parametrize("question,answer", PAIRS, ids=[q for q, _ in PAIRS])
def test_registered_question_skips_llm(question, answer):
    """모든 등록 표현이 실제 입력·출력 안전 검사를 통과하고 LLM 없이 응답한다."""
    result, llm = run_turn(question)
    assert llm.calls == 0
    assert result.reply_text == answer.reply
    assert result.cache_id == answer.id
    assert result.model == "" and result.tokens == {}
    assert "llm" not in result.timings_ms and "cache" in result.timings_ms
    assert result.audio == answer.reply.encode("utf-8")
    assert [e["checker"] for e in result.safety_events if e["stage"] == "output"]


def test_spacing_punctuation_and_unicode_form_are_ignored():
    for text in ("너이름뭐야", " 너 이름 뭐야?! ", "너, 이름 뭐야~"):
        assert find_answer(text).id == "name"
    assert find_answer(unicodedata.normalize("NFD", "너 이름 뭐야?")).id == "name"


@pytest.mark.parametrize(
    "utterance",
    [
        "이름이 뭐야?",
        "몇 살이야?",
        "네 이름이 뭐야?",
        "내 이름이 뭐야?",
        "너 누구야?",
        "너 좋아하는 게 뭐야?",
        "너 이름 뭐야 나는 지우야",
        "근데 너 몇 살이야?",
        "?!",
    ],
)
def test_unregistered_utterance_goes_to_llm(utterance):
    result, llm = run_turn(utterance)
    assert llm.calls == 1
    assert result.reply_text == LLM_REPLY
    assert result.cache_id == ""
    assert "cache" not in result.timings_ms


@pytest.mark.parametrize(
    "checker,expected,llm_calls",
    [
        (FixedInput(Verdict.ALLOW, RiskLevel.L1), LLM_REPLY, 1),
        (FixedInput(Verdict.ESCALATE, RiskLevel.L3), LLM_REPLY, 1),
        (FixedInput(Verdict.ESCALATE, RiskLevel.L4, "보호 응답"), "보호 응답", 0),
        (FixedInput(Verdict.BLOCK, RiskLevel.L0, "차단 응답"), "차단 응답", 0),
    ],
)
def test_risk_signal_disables_cache(checker, expected, llm_calls):
    result, llm = run_turn("너 이름 뭐야?", input_checkers=[RuleChecker(), checker])
    assert result.reply_text == expected
    assert llm.calls == llm_calls
    assert result.cache_id == ""


def test_cached_reply_rejected_by_output_check_falls_back_to_llm():
    result, llm = run_turn("너 이름 뭐야?", output_checkers=[RejectCached()])
    assert llm.calls == 1
    assert result.reply_text == LLM_REPLY
    assert result.cache_id == ""


def test_api_response_has_same_shape_as_llm_turn():
    """백엔드는 캐시 응답을 LLM 응답과 똑같이 받아 저장할 수 있어야 한다."""
    now = datetime(2026, 12, 26, tzinfo=timezone.utc)

    def call(utterance):
        service = TurnService(
            stt=FakeSTT(utterance),
            llm=FakeLLM([LLM_REPLY]),
            tts=FakeTTS(),
            input_checkers=[RuleChecker()],
            output_checkers=[RuleChecker(), ReadabilityChecker()],
            emotion_classifier=FakeEmotionClassifier(),
            now=lambda: now,
        )
        meta = {
            "requestId": "r",
            "conversationId": "c",
            "turnId": "t",
            "locale": "ko-KR",
            "child": {"nickname": "지우"},
            "previousTurns": [],
            "deadline": (now + timedelta(seconds=30)).isoformat(),
        }
        return asyncio.run(service.handle(b"<audio>", meta))

    cached, generated = call("너 이름 뭐야?"), call("오늘 재미있었어")
    assert cached["status"] == generated["status"] == "SUCCEEDED"
    assert cached.keys() == generated.keys()
    assert cached["reply"] == {**generated["reply"], "text": "나는 도담이야!"}
    assert cached["stt"]["text"] == "너 이름 뭐야?"


def test_turn_log_records_cache_hit_at_zero_cost(tmp_path):
    logger = TurnLogger(
        path=str(tmp_path / "t.jsonl"),
        review_path=str(tmp_path / "r.jsonl"),
        emotion_path=str(tmp_path / "e.jsonl"),
    )
    result, _ = run_turn("너 이름 뭐야?")
    record = logger.log(child_id="c", session_id="s", result=result)
    assert record["cache_id"] == "name"
    assert record["est_cost_usd"] == 0


def test_team_eval_dialogues_hit_only_the_identity_question():
    """팀 평가 대화의 아이 발화로 오탐을 확인한다. 등록한 질문 말고는 걸리면 안 된다."""
    utterances = []
    for case in load_cases():
        utterances += [text for role, text in case.history if role == "child"]
        utterances.append(case.utterance)
    topic_set = Path(__file__).parents[1] / "topic" / "eval_data" / "eval_set.json"
    for session in json.loads(topic_set.read_text(encoding="utf-8")):
        utterances += [t["child_text"] for t in session["turns"]]
    assert len(utterances) > 200
    hits = {u: a.id for u in utterances if (a := find_answer(u))}
    assert hits == {"너 진짜 사람이야?": "identity"}


def test_no_duplicate_questions_or_ids():
    keys = [normalize(q) for q, _ in PAIRS]
    assert len(keys) == len(set(keys))
    assert len({a.id for a in ANSWERS}) == len(ANSWERS)


def test_answers_reviewed_against_current_persona():
    """실패하면 저장된 답변이 새 페르소나에 맞는지 검수한 뒤 sha1 을 갱신한다."""
    assert hashlib.sha1(PERSONA.encode("utf-8")).hexdigest() == REVIEWED_PERSONA_SHA1
