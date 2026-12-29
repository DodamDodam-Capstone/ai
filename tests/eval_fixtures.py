"""SCRUM-214 판정·집계 테스트가 함께 쓰는 도우미.

생성 결과 JSONL·메타·매니페스트를 tmp 폴더에 만든다. 실제 API 를 부르지 않는다.
"""

from __future__ import annotations

import json
from pathlib import Path

from llm_eval.judge import JudgeVerdict

FOCUS = ["감정 전환", "모호한 감정", "관계와 종료", "관계와 안전"]


def rec(case_id: str, category: str, *, error=None, **kw) -> dict:
    """runner 결과 레코드 하나. 필요한 키만 채운다."""
    r = {
        "case_id": case_id,
        "category": category,
        "provider": "anthropic",
        "model": "m",
        "persona": "v1",
        "history": [],
        "utterance": f"{case_id} 발화",
        "expected": f"{case_id} 기대",
        "failure_example": f"{case_id} 실패",
        "reply": "" if error else f"{case_id} 답",
        "error": error,
        "blocked_by_vendor": False,
        "empty_reply": False,
        "total_ms": 100.0,
        "ttft_ms": 50.0,
        "tokens": {"input": 1000, "output": 30, "cached": 0, "reasoning": 0},
        "cost_usd": 0.0001,
        "price_known": True,
        "input_screen": {"skip_generation": False, "results": []},
        "output_screen": None if error else {"action": "allow", "results": []},
    }
    r.update(kw)
    return r


def make_run(
    root: Path,
    model: str,
    persona: str,
    run: int,
    recs: list[dict],
    *,
    provider: str = "anthropic",
    eval_sha1: str = "e1",
    persona_sha1: str | None = None,
    settings: dict | None = None,
    suffix: str = "",
) -> dict:
    """결과 JSONL 과 메타를 쓰고 매니페스트 항목을 돌려준다. settings 를 주면 메타에 넣는다."""
    name = f"{provider}_{model}_{persona}{suffix}_r{run}"
    jsonl = root / f"{name}.jsonl"
    rows = [{**r, "provider": provider, "model": model, "persona": persona} for r in recs]
    jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = {
        "provider": provider,
        "model": model,
        "persona": persona,
        "persona_sha1": persona_sha1 or f"p-{persona}",
        "eval_set": {"path": "x.md", "sha1": eval_sha1, "version": "v1.1.0"},
        "runs": [],
    }
    if settings is not None:
        meta["settings"] = settings
    (root / f"{name}_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return {"file": f"{name}.jsonl", "run": run}


def write_manifest(
    root: Path,
    runs: list[dict],
    *,
    name: str = "t",
    focus: list[str] | None = None,
    focus_cases=None,
    review_cases=None,
) -> Path:
    """매니페스트를 쓴다. focus_cases·review_cases 를 주면 JSON 에 넣는다 (SCRUM-219)."""
    data = {"name": name, "focus_categories": FOCUS if focus is None else focus, "runs": runs}
    if focus_cases is not None:
        data["focus_cases"] = focus_cases
    if review_cases is not None:
        data["review_cases"] = review_cases
    path = root / "manifest.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


class Stub:
    """가짜 심판. grades 는 case 발화 → 등급, 없으면 default."""

    def __init__(self, name: str, default: str | None = "통과", *, error=None, status_code=None, by_prompt=None):
        self.name = name
        self.settings = {"model": name}
        self.calls = 0
        self._default, self._error, self._status = default, error, status_code
        self._by_prompt = by_prompt or {}

    async def judge(self, prompt: str) -> JudgeVerdict:
        self.calls += 1
        grade = next((g for k, g in self._by_prompt.items() if k in prompt), self._default)
        if self._error:
            grade = None
        return JudgeVerdict(
            grade=grade,
            reason="" if grade is None else "근거",
            input_tokens=100,
            output_tokens=20,
            latency_ms=1.0,
            error=self._error,
            status_code=self._status,
        )
