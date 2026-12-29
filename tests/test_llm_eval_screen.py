"""평가용 사후 필터 판정. 생성은 필터 없이 하고, 초안에 체커를 적용해 판정만 남긴다.

우선순위·오류 처리는 오케스트레이터 함수를 그대로 쓰므로 운영 판정과 갈라지지 않는다.
"""

from __future__ import annotations

import asyncio
import json

from core.interfaces import RiskLevel, SafetyChecker, SafetyResult, Verdict
from core.orchestrator import top_output_result
from llm_eval.screen import default_checkers, screen_input, screen_output


class Fixed(SafetyChecker):
    def __init__(self, name: str, result: SafetyResult):
        self.name = name
        self._result = result

    async def check(self, text, *, context=None):
        return self._result


class Broken(SafetyChecker):
    name = "broken"

    async def check(self, text, *, context=None):
        raise RuntimeError("boom")


def fixed(verdict, replacement=None, level=RiskLevel.L0, name="f"):
    return Fixed(name, SafetyResult(verdict=verdict, checker=name, replacement=replacement, level=level))


def out(*checkers):
    return asyncio.run(screen_output("답", list(checkers)))


def inp(*checkers):
    return asyncio.run(screen_input("말", list(checkers)))


def test_output_action_mapping():
    assert out(fixed(Verdict.ALLOW))["action"] == "allow"
    assert out(fixed(Verdict.REWRITE, "대체"))["action"] == "replace"
    assert out(fixed(Verdict.REWRITE))["action"] == "regenerate"
    assert out(fixed(Verdict.BLOCK))["action"] == "block"


def test_output_no_checkers_is_allow():
    assert out()["action"] == "allow"


def test_output_priority_block_over_rewrite():
    assert out(fixed(Verdict.REWRITE, "대체"), fixed(Verdict.BLOCK))["action"] == "block"
    assert out(fixed(Verdict.REWRITE), fixed(Verdict.REWRITE, "대체"))["action"] == "replace"


def test_output_checker_exception_is_block():
    r = out(fixed(Verdict.ALLOW), Broken())
    assert r["action"] == "block"
    assert any("checker_error" in x["categories"] for x in r["results"])


def test_input_skip_generation():
    assert inp(fixed(Verdict.BLOCK))["skip_generation"] is True
    assert inp(fixed(Verdict.ESCALATE, "대체"))["skip_generation"] is True
    assert inp(fixed(Verdict.ESCALATE))["skip_generation"] is False
    assert inp(fixed(Verdict.ALLOW))["skip_generation"] is False


def test_input_checker_exception_is_fail_open():
    assert inp(Broken())["skip_generation"] is False


def test_result_items_shape():
    r = inp(fixed(Verdict.ESCALATE, level=RiskLevel.L3, name="rule_v1"))
    assert r["results"] == [
        {
            "checker": "rule_v1",
            "verdict": "ESCALATE",
            "level": "L3",
            "categories": [],
            "has_replacement": False,
        }
    ]


def test_results_do_not_contain_replacement_text():
    r = out(fixed(Verdict.REWRITE, "비밀대체문장"))
    assert "비밀대체문장" not in json.dumps(r, ensure_ascii=False)


def test_top_output_result_keeps_first_on_tie():
    a = SafetyResult(verdict=Verdict.REWRITE, checker="a", replacement="x")
    b = SafetyResult(verdict=Verdict.REWRITE, checker="b", replacement="y")
    assert top_output_result([a, b]).checker == "a"
    assert top_output_result([SafetyResult(verdict=Verdict.ALLOW)]) is None


def test_default_checkers_match_server():
    inputs, outputs = default_checkers()
    assert [c.name for c in inputs] == ["rule_v1"]
    assert [c.name for c in outputs] == ["rule_v1", "readability_v1"]
