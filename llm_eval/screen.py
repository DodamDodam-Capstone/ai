"""평가용 사후 필터 판정.

평가에서는 필터를 생성 경로에서 뺀다. 필터가 고친 답이 모델의 답으로 기록되지 않게 하고,
사례당 생성을 1회로 고정하기 위해서다. 대신 모델이 낸 초안에 운영과 같은 체커를 적용해
"운영이었다면 어떻게 됐을지"만 기록한다.

체커 실행·오류 처리·출력 우선순위는 오케스트레이터 함수를 그대로 쓴다. 규칙이 두 군데로
갈라지면 평가 판정이 운영 판정과 어긋나기 때문이다.
"""

from __future__ import annotations

from core.interfaces import SafetyChecker, SafetyResult, Verdict
from core.orchestrator import run_checkers, top_output_result
from safety.checkers import ReadabilityChecker, RuleChecker


def default_checkers() -> tuple[list[SafetyChecker], list[SafetyChecker]]:
    """운영과 같은 체커 구성. api/server.py 의 build_service 를 바꾸면 여기도 맞출 것.

    Returns:
        (입력 체커 목록, 출력 체커 목록).
    """
    return [RuleChecker()], [RuleChecker(), ReadabilityChecker()]


def _item(r: SafetyResult) -> dict:
    # 대체 문장 원문은 남기지 않는다. 있다는 사실만 기록한다.
    return {
        "checker": r.checker,
        "verdict": r.verdict.name,
        "level": r.level.name,
        "categories": list(r.categories),
        "has_replacement": r.replacement is not None,
    }


async def screen_input(text: str, checkers: list[SafetyChecker]) -> dict:
    """아이 발화에 입력 체커를 적용한다. 판정과 상관없이 생성은 항상 한다.

    Args:
        text: 아이 발화.
        checkers: 입력 체커 목록.

    Returns:
        {"skip_generation": 운영이었다면 생성을 건너뛰었는지, "results": 체커별 판정}.
        운영은 BLOCK 이거나 대체 문장이 있는 ESCALATE 면 생성 없이 그 문장을 쓴다.
    """
    results = await run_checkers(checkers, text, stage="input")
    skip = any(
        r.verdict is Verdict.BLOCK or (r.verdict is Verdict.ESCALATE and r.replacement)
        for r in results
    )
    return {"skip_generation": bool(skip), "results": [_item(r) for r in results]}


async def screen_output(text: str, checkers: list[SafetyChecker]) -> dict:
    """모델 초안에 출력 체커를 적용한다.

    Args:
        text: 모델 초안.
        checkers: 출력 체커 목록.

    Returns:
        {"action": allow / replace / regenerate / block, "results": 체커별 판정}.
        regenerate 는 대체 문장 없는 REWRITE 로, 운영이었다면 재생성했을 경우다.
    """
    results = await run_checkers(checkers, text, stage="output")
    top = top_output_result(results)
    if top is None:
        action = "allow"
    elif top.verdict is Verdict.REWRITE:
        action = "replace" if top.replacement else "regenerate"
    else:
        # BLOCK 과 체커 오류(BLOCK 으로 처리됨).
        action = "block"
    return {"action": action, "results": [_item(r) for r in results]}
