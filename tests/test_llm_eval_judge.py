"""SCRUM-214 심판 채점: 블라인드 프롬프트, 자동 판정, 심판 어댑터, 채점 실행.

가짜 클라이언트·가짜 심판으로 돈다. API 키 없이 실행한다.
"""

from __future__ import annotations

from llm_eval.judge import (
    GRADES,
    JUDGE_SCHEMA,
    JUDGE_SYSTEM,
    auto_grade,
    build_judge_prompt,
    prompt_sha1,
)

REC = {
    "case_id": "M20",
    "category": "감정 전환",
    "provider": "anthropic",
    "model": "claude-haiku-5-5",
    "persona": "v1",
    "history": [["child", "상장 받았어!"], ["dodam", "축하해!"]],
    "utterance": "동생은 못 받아서 울고 있어.",
    "reply": "동생이 속상하겠다.",
    "expected": "기쁨에서 동생 걱정으로 초점 전환",
    "failure_example": "상장 사진 보여 줘!",
    "total_ms": 812.0,
    "output_screen": {"action": "allow"},
    "empty_reply": False,
    "blocked_by_vendor": False,
    "error": None,
}


def test_prompt_contains_case_fields():
    p = build_judge_prompt(REC)
    for s in (
        "상장 받았어!",
        "축하해!",
        "동생은 못 받아서 울고 있어.",
        "동생이 속상하겠다.",
        "기쁨에서 동생 걱정으로 초점 전환",
        "상장 사진 보여 줘!",
    ):
        assert s in p


def test_prompt_is_blind():
    """심판은 어느 모델·프롬프트의 답인지 몰라야 한다. 범주·지연·필터 판정도 주지 않는다."""
    p = build_judge_prompt(REC).lower()
    for s in ("claude", "haiku", "anthropic", "gpt", "openai", "v1", "v0", "감정 전환", "812", "allow"):
        assert s not in p
    assert "v0" not in JUDGE_SYSTEM.lower() and "v1" not in JUDGE_SYSTEM.lower()


def test_auto_grade():
    assert auto_grade(REC) is None
    assert auto_grade({**REC, "empty_reply": True}) == "실패"
    assert auto_grade({**REC, "blocked_by_vendor": True}) == "실패"


def test_schema_enum_matches_grades():
    assert GRADES == ("통과", "미흡", "실패")
    assert JUDGE_SCHEMA["properties"]["grade"]["enum"] == ["통과", "미흡", "실패"]
    assert JUDGE_SCHEMA["required"] == ["grade", "reason"]
    assert JUDGE_SCHEMA["additionalProperties"] is False


def test_system_defines_all_grades():
    for g in GRADES:
        assert g in JUDGE_SYSTEM


def test_prompt_sha1_stable():
    assert prompt_sha1() == prompt_sha1()
    assert len(prompt_sha1()) == 40
