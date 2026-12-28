"""고정 멘트 모음 (SCRUM-153). ID 와 문구가 음성 파일의 기준이 된다."""

from __future__ import annotations

import asyncio

from context.answer_cache import ANSWERS
from core.fakes import FakeLLM, FakeSTT, FakeTTS
from core.fixed_phrases import FIXED_PHRASES
from core.interfaces import Verdict
from core.orchestrator import TurnOrchestrator
from safety.checkers import ReadabilityChecker, RuleChecker


def test_ids_and_texts_are_pinned():
    """문구를 바꾸면 실패한다. 음성을 만든 뒤라면 그 ID 의 음성도 다시 만들 것."""
    assert FIXED_PHRASES == {
        "retry": "잘 못 들었어! 다시 한 번 말해줄래?",
        "fallback": "음… 난 잘 모르겠어! 우리 다른 이야기 해볼까?",
        "urgent_adult": "옆에 어른 있어? 가서 보여주자.\n도담이는 여기서 기다릴게.",
        "protect": "얘기해줘서 고마워.\n그건 네 잘못이 아니야.\n도담이는 계속 듣고 있을게.",
        "danger_request": "그건 다칠 수 있어.\n어른이랑 같이 알아보자.",
    }


def test_ids_do_not_collide_with_cached_answers():
    """둘 다 음성 파일 이름이 될 수 있으므로 ID 가 겹치면 안 된다."""
    assert not set(FIXED_PHRASES) & {a.id for a in ANSWERS}


def test_phrases_pass_output_checks():
    for text in FIXED_PHRASES.values():
        for checker in (RuleChecker(), ReadabilityChecker()):
            result = asyncio.run(checker.check(text, context={"stage": "output"}))
            assert result.verdict is Verdict.ALLOW, text


def test_empty_speech_uses_retry_phrase():
    llm = FakeLLM(["안 쓰임"])
    orch = TurnOrchestrator(
        stt=FakeSTT(""), llm=llm, tts=FakeTTS(), input_checkers=[], output_checkers=[]
    )
    result = asyncio.run(orch.run(b"", profile={"name": "지우"}, history=[]))
    assert result.reply_text == FIXED_PHRASES["retry"]
    assert llm.calls == 0
