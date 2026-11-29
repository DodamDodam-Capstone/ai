"""눈높이 검사 기준 (SCRUM-198).

대상 연령이 7~10세로 바뀌었는데 기준은 4~7세 시절 값(3문장, 40자)이었다.
페르소나는 "3문장 이내 + 마지막 질문" 을 요구해 모델이 4문장을 자주 쓰고,
재생성해도 걸려 SAFE_FALLBACK 으로 끝나는 턴이 절반 가까이 됐다(Gemini 실측).
기준을 최대 4문장, 문장당 50자로 올리고 경계를 고정한다.

테스트 문장은 모두 직접 만든 예문이다.
"""

from __future__ import annotations

import asyncio

from core.interfaces import Verdict
from safety.checkers import ReadabilityChecker


def check(text: str):
    return asyncio.run(ReadabilityChecker().check(text, context={"stage": "output"}))


def test_four_sentences_pass():
    """공감·본론·질문으로 이어지는 4문장 답은 통과한다."""
    r = check("배가 많이 아프구나. 많이 힘들지? 엄마한테 꼭 말해 봐. 지금 말할 수 있어?")
    assert r.verdict is Verdict.ALLOW


def test_five_sentences_are_regenerated():
    r = check("배가 아프구나. 많이 힘들지? 엄마한테 말해 봐. 아빠도 좋아. 지금 말할 수 있어?")
    assert r.verdict is Verdict.REWRITE
    assert r.categories == ["too_many_sentences"]


def test_fifty_char_sentence_passes():
    assert check("가" * 50 + ".").verdict is Verdict.ALLOW


def test_fifty_one_char_sentence_is_regenerated():
    r = check("가" * 51 + ".")
    assert r.verdict is Verdict.REWRITE
    assert r.categories == ["sentence_too_long"]


def test_newline_still_separates_sentences():
    """줄바꿈만으로 나열해도 문장 수 상한을 피하지 못한다 (기존 동작 유지)."""
    r = check("하나\n둘\n셋\n넷\n다섯")
    assert r.verdict is Verdict.REWRITE
    assert r.categories == ["too_many_sentences"]
