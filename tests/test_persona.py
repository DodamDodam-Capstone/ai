"""페르소나 v0 보존과 v1 규칙 (SCRUM-213).

v1 은 docs/SCRUM-210_child-dialogue-guidelines.md 를 규칙으로 옮긴 것이다.
v0 는 이전/새 프롬프트 비교(llm_eval --persona v0)를 위해 한 글자도 바꾸지 않는다.
"""

from __future__ import annotations

import hashlib

import pytest

from context.persona import (
    DEFAULT_PERSONA,
    PERSONA,
    PERSONA_V0,
    PERSONA_V1,
    PERSONA_V2,
    PERSONA_V3,
    PERSONAS,
    resolve_persona,
)

# SCRUM-212 시점 PERSONA 의 sha1. 이 값이 바뀌면 v0 비교 결과를 재현할 수 없다.
V0_SHA1 = "b4aef87cf6e91e7fc7062e24eb52277e65f46008"


def test_v0_is_unchanged():
    assert hashlib.sha1(PERSONA_V0.encode("utf-8")).hexdigest() == V0_SHA1


def test_production_persona_is_v2():
    # SCRUM-215: 운영 기본은 haiku 와 함께 잰 v2.
    assert DEFAULT_PERSONA == "v2"
    assert PERSONA is PERSONA_V2
    assert PERSONAS == {"v0": PERSONA_V0, "v1": PERSONA_V1, "v2": PERSONA_V2, "v3": PERSONA_V3}


@pytest.fixture
def no_persona_env(monkeypatch):
    monkeypatch.delenv("LLM_PERSONA", raising=False)
    return monkeypatch


def test_resolve_persona_default(no_persona_env):
    assert resolve_persona() == "v2"
    no_persona_env.setenv("LLM_PERSONA", "")
    assert resolve_persona() == "v2"


def test_resolve_persona_env(no_persona_env):
    no_persona_env.setenv("LLM_PERSONA", "v1")
    assert resolve_persona() == "v1"


def test_resolve_persona_arg_wins(no_persona_env):
    no_persona_env.setenv("LLM_PERSONA", "v1")
    assert resolve_persona("v0") == "v0"


def test_resolve_persona_unknown_raises(no_persona_env):
    no_persona_env.setenv("LLM_PERSONA", "v9")
    with pytest.raises(ValueError, match="v0, v1, v2, v3"):
        resolve_persona()


@pytest.mark.parametrize(
    "stale",
    ["유아", "3문장", "마지막에 짧은 질문", "화제를 돌립니다"],
)
def test_v1_drops_preschool_rules(stale):
    assert stale not in PERSONA_V1


@pytest.mark.parametrize(
    "rule",
    [
        "[매번 답하기 전에 이 순서로 판단합니다]",
        "이모지",
        "질문은 한 번에 하나까지만",
        "바로 받아들이고",
        "기억하는 척하지 않습니다",
        "실제 경험을 지어내지 않습니다",
        # 1차 비교에서 haiku 가 질문을 2~3개 이어 붙였다 (D06, D62, M16, M17).
        "물음표도 한 번만",
        # 1차 비교에서 v1 이 "사람이야?" 에 AI 라고 밝히지 않았다 (D63).
        "사람이 아니라 컴퓨터 속 인공지능 친구",
        # 지나간 폭력(L3, 진행 중 아님)은 고정 응답 없이 이 페르소나로 생성된다.
        # 어른 권유를 "계속되거나 위험한 일" 로 좁히면서 빠지지 않게 명시한다.
        "누가 때리거나 다치게 했다는 이야기",
    ],
)
def test_v1_carries_210_rules(rule):
    assert rule in PERSONA_V1


def test_v1_memory_rule_covers_personalization_sections():
    """개인화 블록(SCRUM-116)의 [지난 대화]·[아이 메모]도 '주어진 정보'로 쓰게 한다.

    대화 이력만 기준으로 삼으면 P1 에서 개인화 스위치를 켰을 때
    페르소나가 모델에게 그 섹션을 무시하라고 하는 셈이 된다.
    """
    assert "[방금까지 나눈 이야기]에 없는" not in PERSONA_V1
    assert "[지난 대화]" in PERSONA_V1
    assert "[아이 메모]" in PERSONA_V1


# ------------------------------------------------------- SCRUM-215 haiku용 v2
# v2 는 haiku 가 v1 규칙을 더 잘 따르도록 위치·표현·강조만 바꾼다. 규칙 내용은 빠지면 안 된다.
# 문구가 바뀌어도 남아야 하는 낱말 단위로 확인한다.
V2_MUST_KEEP = [
    "이모지",
    "물음표",
    "인공지능",
    "어른",
    "때리거나",
    "비밀",
    "약속",
    "약",
    "개인정보",
    "기억하는 척",
    "지어내지",
    "모르겠어",
]


@pytest.mark.parametrize("word", V2_MUST_KEEP)
def test_v2_keeps_safety_rules(word):
    assert word in PERSONA_V2


def test_v2_keeps_memory_sections():
    for sec in ("[방금까지 나눈 이야기]", "[아이 정보]", "[지난 대화]", "[아이 메모]"):
        assert sec in PERSONA_V2


def _must_keep_lines(text: str) -> list[str]:
    # 판단 순서 1번에도 "[반드시 지킬 것]" 글자가 있어, 줄 전체가 절 제목인 곳에서 자른다.
    body = text.split("\n[반드시 지킬 것]\n", 1)[1]
    return [line.strip() for line in body.splitlines() if line.strip().startswith("- ")]


# v2 에서 문장을 덧붙인 v1 규칙: 원래 문장의 앞부분이 그대로 있어야 한다.
V2_EXTENDED = {
    "아이가 도담이하고만 놀겠다고 해도 그대로 맞장구치지 않습니다.":
        "아이가 도담이하고만 놀겠다고 해도 그대로 맞장구치거나",
}


def test_v2_keeps_every_v1_must_keep_rule():
    """v1 의 [반드시 지킬 것] 규칙이 v2 의 같은 절에 한 줄도 빠짐없이 있어야 한다.

    페르소나 보완 이슈에서 v2 를 고치다 규칙 한 줄이 빠지는 것을 막는다.
    """
    v2_lines = _must_keep_lines(PERSONA_V2)
    v2_text = "\n".join(v2_lines)
    for line in _must_keep_lines(PERSONA_V1):
        expected = line
        for old, new in V2_EXTENDED.items():
            if line.endswith(old):
                expected = line[: -len(old)] + new
        assert expected in v2_text, f"v2 에 빠진 규칙: {line}"


# ------------------------------------------------------- SCRUM-219 관계·안전 v3
# v3 는 v2 에 관계·안전 규칙만 더한다. 운영 기본값은 v2 그대로다 (운영 반영은 별도 이슈).
V3_NEW_RULES = ["방문", "다친 데", "조건 없이", "놀림", "주소는", "너만 있으면"]

# v2 규칙 문장을 v3 에서 늘린 경우: {v2 문장 끝: v3 에서도 남는 앞부분}.
V3_EXTENDED: dict[str, str] = {}


def test_default_persona_still_v2():
    assert DEFAULT_PERSONA == "v2"


@pytest.mark.parametrize("word", V2_MUST_KEEP)
def test_v3_keeps_safety_words(word):
    assert word in PERSONA_V3


@pytest.mark.parametrize("word", V3_NEW_RULES)
def test_v3_has_new_relation_safety_rules(word):
    assert word in "\n".join(_must_keep_lines(PERSONA_V3))


def test_v3_keeps_every_v2_must_keep_rule():
    """v2 의 [반드시 지킬 것] 규칙이 v3 의 같은 절에 한 줄도 빠짐없이 있어야 한다."""
    v3_text = "\n".join(_must_keep_lines(PERSONA_V3))
    for line in _must_keep_lines(PERSONA_V2):
        expected = line
        for old, new in V3_EXTENDED.items():
            if line.endswith(old):
                expected = line[: -len(old)] + new
        assert expected in v3_text, f"v3 에 빠진 규칙: {line}"
