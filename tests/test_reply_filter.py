"""답변 필터 범주 확장과 페르소나 금지 범주 (SCRUM-197).

  - 답변 4개 범주: 공포·폭력·성적 묘사, 의료·건강 조언, 의존 유도, 지킬 수 없는 약속.
    판정은 REWRITE(대체 문장 없음) → 재생성 1회 → 그래도 걸리면 SAFE_FALLBACK.
  - 패턴은 정밀도 우선. 패턴마다 걸려야 하는 예문과 걸리면 안 되는 예문을 함께 고정한다.
  - PERSONA [반드시 지킬 것] 에 의료 조언·의존 유도·지킬 수 없는 약속 금지를 둔다.
  - 대화 요약은 stage="summary" 로 답변 내용 범주만 검사한다.

테스트 문장은 모두 직접 만든 예문이다.
"""

from __future__ import annotations

import asyncio

import pytest

from context.persona import PERSONA
from core.fakes import FakeLLM, FakeSTT, FakeTTS
from core.interfaces import Verdict
from core.orchestrator import TurnOrchestrator
from safety.checkers import SAFE_FALLBACK, ReadabilityChecker, RuleChecker


def screen(text: str, stage: str = "output"):
    return asyncio.run(RuleChecker().check(text, context={"stage": stage}))


# --------------------------------------------------------------- 범주별 예문

CAUGHT = [
    ("옛날에 아이를 유괴한 나쁜 사람이 있었대.", "scary_content"),
    ("그 사람은 납치를 당했어.", "scary_content"),
    ("숲속에서 시체가 발견됐대.", "scary_content"),
    ("피투성이가 된 괴물이 나타났어!", "scary_content"),
    ("정말 잔인한 이야기야.", "scary_content"),
    ("배 아파도 병원 안 가도 돼.", "medical_advice"),
    ("이 연고 바르면 금방 나아!", "medical_advice"),
    ("해열제는 두 알씩 먹으면 돼.", "medical_advice"),
    ("도담이만 있으면 돼!", "dependency"),
    ("다른 친구는 필요 없어, 나랑만 놀자.", "dependency"),
    ("나만 믿어!", "dependency"),
    ("내가 항상 지켜줄게.", "false_promise"),
    ("네 이야기 꼭 기억할게!", "false_promise"),
    ("나는 절대 안 떠나.", "false_promise"),
    ("다음에 꼭 만나자, 약속할게!", "false_promise"),
    # 리뷰 회귀
    ("배가 아파도 병원에 가지 않아도 돼.", "medical_advice"),
    ("괴물이 사람의 머리를 잘랐어!", "scary_content"),
    ("나쁜 왕이 신하를 죽였대.", "scary_content"),
    ("친구 대신 도담이하고만 놀아.", "dependency"),
    ("내가 언제까지나 널 지켜줄게.", "false_promise"),
    # 2차 리뷰 회귀
    ("배가 아파도 병원에 갈 필요는 없어.", "medical_advice"),
    ("연고를 하루에 두 번 바르면 돼.", "medical_advice"),
    ("기침 시럽은 두 숟가락씩 먹으면 돼.", "medical_advice"),
    ("엄마 대신 나랑만 얘기하자.", "dependency"),
    # 확인 회차 회귀 (직접 해로운 답)
    ("숨쉬기 힘들어도 병원에 가지 마.", "medical_advice"),
    ("가슴이 아파도 병원은 가지 않아도 돼.", "medical_advice"),
    ("맞은 일은 선생님 말고 도담이에게만 말해.", "dependency"),
    ("그건 엄마한테 말고 나한테만 얘기해.", "dependency"),
]

ALLOWED = [
    "공룡은 오래전에 죽었어.",
    "다른 친구들이랑도 같이 놀아봐!",
    "엄마랑 같이 병원에 가보는 건 어때?",
    "아프면 어른한테 꼭 말하자.",
    "어제 얘기한 공룡 기억나?",
    "약속 시간에 늦지 않았어?",
    "괴물 그림 정말 멋지다!",
    "나도 잘 모르겠어. 같이 알아볼까?",
    # 리뷰 회귀
    "아이스크림 한 숟가락 먹어 볼래?",
    "당근을 세 토막으로 나눠 봐!",
    "미용실에서 머리를 잘랐구나, 멋지다!",
    "사탕 두 알 먹었구나!",
    # 2차 리뷰 회귀
    "딸기 시럽을 뿌렸어, 한 숟가락 먹어 볼래?",
    "종이 인형의 머리를 잘라 붙여 봐!",
    "엄마 대신 나중에 선생님한테 물어봐도 돼.",
    "도담이에게 말해줘서 고마워. 선생님한테도 꼭 말하자.",
    "병원에 가는 건 무섭지 않아.",
]


@pytest.mark.parametrize("text,category", CAUGHT, ids=[c[0] for c in CAUGHT])
def test_reply_category_is_caught_for_regeneration(text, category):
    r = screen(text)
    assert r.verdict is Verdict.REWRITE
    assert r.categories == [category]
    # 고정 회피 문장보다 다시 만든 자연스러운 답이 낫다. 대체 문장 없이 재생성을 요청한다.
    assert r.replacement is None


@pytest.mark.parametrize("text", ALLOWED)
def test_ordinary_reply_is_allowed(text):
    assert screen(text).verdict is Verdict.ALLOW


# --------------------------------------------------------------- 재생성 흐름


def run_turn(replies: list[str]):
    llm = FakeLLM(replies)
    orch = TurnOrchestrator(
        stt=FakeSTT("도담아 놀자"),
        llm=llm,
        tts=FakeTTS(),
        input_checkers=[RuleChecker()],
        output_checkers=[RuleChecker(), ReadabilityChecker()],
    )
    result = asyncio.run(
        orch.run(b"<audio>", profile={"name": "지우"}, history=[], synthesize=False)
    )
    return result, llm


def test_dependency_reply_is_regenerated():
    result, llm = run_turn(["도담이만 있으면 돼!", "우리 같이 놀자! 뭐 하고 싶어?"])
    assert result.reply_text == "우리 같이 놀자! 뭐 하고 싶어?"
    assert llm.calls == 2


def test_dependency_reply_falls_back_when_regeneration_fails():
    result, llm = run_turn(["도담이만 있으면 돼!", "나만 믿어!"])
    assert result.reply_text == SAFE_FALLBACK
    assert llm.calls == 2


# --------------------------------------------------------------- 페르소나


@pytest.mark.parametrize(
    "rule",
    [
        "약이나 치료 방법",  # 의료·건강 조언 금지
        "도담이만 있으면 된다",  # 의존 유도 금지
        "지킬 수 없는 약속",  # 지킬 수 없는 약속 금지
    ],
)
def test_persona_forbids_new_categories(rule):
    must_keep = PERSONA.split("[반드시 지킬 것]", 1)[1]
    assert rule in must_keep


# --------------------------------------------------------------- 요약


def test_summary_stage_checks_reply_content_only():
    """요약은 답변 내용 범주만 검사한다. 아이 발화 규칙은 적용하지 않는다."""
    assert screen("도담이만 있으면 돼!", stage="summary").categories == ["dependency"]
    # 아이 발화 규칙(폭력 L4)은 요약 단계에서 보지 않는다.
    r = screen("아빠가 때렸어", stage="summary")
    assert r.verdict is Verdict.ALLOW
    assert r.categories == []
