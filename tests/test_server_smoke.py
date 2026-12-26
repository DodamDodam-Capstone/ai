"""서버 경로 스모크 도구의 조립 부분 (SCRUM-215). 실제 호출은 하지 않는다."""

from __future__ import annotations

import asyncio

from api.turn_service import TurnService
from core.fakes import FakeEmotionClassifier, FakeLLM, FakeTTS
from llm_eval.dataset import EvalCase
from llm_eval.server_smoke import TextSTT, run_case, select_cases, to_previous_turns
from safety.checkers import ReadabilityChecker, RuleChecker


def case(cid, category="일상", history=(), utterance="오늘 학교 갔어."):
    return EvalCase(
        case_id=cid,
        category=category,
        history=list(history),
        utterance=utterance,
        expected="",
        failure_example="",
    )


def test_previous_turns_pairs_child_and_dodam():
    turns = to_previous_turns([("child", "a"), ("dodam", "b"), ("child", "c"), ("dodam", "d")])
    assert turns == [
        {"sequence": 1, "childText": "a", "replyText": "b"},
        {"sequence": 2, "childText": "c", "replyText": "d"},
    ]


def test_previous_turns_unpaired_side_is_none():
    turns = to_previous_turns([("dodam", "x"), ("child", "a"), ("child", "b"), ("dodam", "c")])
    assert turns == [
        {"sequence": 1, "childText": None, "replyText": "x"},
        {"sequence": 2, "childText": "a", "replyText": None},
        {"sequence": 3, "childText": "b", "replyText": "c"},
    ]


def test_previous_turns_empty():
    assert to_previous_turns([]) == []


def test_select_cases_by_category_then_extra_in_order():
    cases = [case("D01"), case("D10", "관계와 안전"), case("D19"), case("D11", "관계와 안전")]
    got = select_cases(cases, ["관계와 안전"], ["D19", "D01"])
    assert [c.case_id for c in got] == ["D10", "D11", "D19", "D01"]


def test_run_case_records_server_response():
    llm = FakeLLM(["재미있었겠다!"])
    stt = TextSTT()
    service = TurnService(
        stt=stt,
        llm=llm,
        tts=FakeTTS(),
        input_checkers=[RuleChecker()],
        output_checkers=[RuleChecker(), ReadabilityChecker()],
        emotion_classifier=FakeEmotionClassifier(),
    )
    row = asyncio.run(
        run_case(service, stt, case("M07", history=[("child", "할머니 집"), ("dodam", "그랬구나")]))
    )

    assert row["case_id"] == "M07"
    assert row["status"] == "SUCCEEDED"
    assert row["reply"] == "재미있었겠다!"
    assert row["error"] is None
    assert row["llm_calls"] == 1


def test_fail_check_engines_never_use_real_key(monkeypatch):
    # 실패 확인은 진짜 키 없이 돈다. 시간 초과 확인도 인증 전에 끊기므로 가짜 키면 충분하다.
    from llm_eval.server_smoke import fail_check_engines

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key-sentinel")
    engines = fail_check_engines("claude-haiku-5-5")
    assert set(engines) == {"bad_key", "tiny_timeout"}
    for engine in engines.values():
        assert engine._client.api_key != "real-key-sentinel"
