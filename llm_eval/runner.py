"""평가셋을 한 모델로 돌려 사례마다 결과를 기록한다.

- 필터 없이 사례당 1회 생성한다. 입력·출력 판정은 llm_eval/screen.py 로 사후 기록한다.
- 사례는 순차 실행한다. 병렬로 돌리면 지연 측정이 서로 섞인다.
- 사례가 끝날 때마다 JSONL 한 줄을 append 한다. 중간에 멈춰도 끝난 사례는 남는다.
- 한도 초과(rate_limit)는 기록 없이 실행을 멈춘다. 그 사례는 이어하기 때 다시 돈다.
- 이어하기는 오류 없이 끝난 사례만 건너뛴다. 요약은 사례별 마지막 레코드를 쓴다.

레코드 키는 공급사와 상관없이 RECORD_KEYS 와 같다. SCRUM-214 채점에 쓰도록 기대 행동과
실패 예시를 응답 옆에 함께 남긴다. 입력은 가상 발화뿐이므로 실제 아동 정보는 없다.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from context.persona import DEFAULT_PERSONA, PERSONAS, build_dynamic_context
from context.personalization import build_prompt_block
from core.interfaces import LLMEngine, SafetyChecker
from llm_eval.dataset import EvalCase, eval_set_version, file_sha1
from llm_eval.screen import default_checkers, screen_input, screen_output
from telemetry.logger import estimate_cost, is_priced

# 가상 아동 프로필. 관심사는 비운다 (답변이 관심사로 끌려가 비교가 흐려지지 않게).
PROFILE = {"name": "하늘", "age": 8, "interests": []}
# 오케스트레이터와 같은 생성 상한.
MAX_OUTPUT_TOKENS = 200

RECORD_KEYS = (
    "case_id",
    "category",
    "provider",
    "model",
    "settings",
    "persona",
    "history",
    "utterance",
    "expected",
    "failure_example",
    "reply",
    "error",
    "error_detail",
    "finish_reason",
    "blocked_by_vendor",
    "empty_reply",
    "total_ms",
    "ttft_ms",
    "ttft_available",
    "tokens",
    "cost_usd",
    "price_known",
    "input_screen",
    "output_screen",
    "run_at",
)

_ACTIONS = ("allow", "replace", "regenerate", "block")


class RateLimited(Exception):
    """한도 초과로 실행을 멈췄다는 신호. 인자는 멈춘 사례 ID."""


class ConfigError(Exception):
    """설정 오류(400/401/403/404)로 실행을 멈췄다는 신호.

    키 만료·모델명 오타·모델이 지원하지 않는 인자는 모든 사례에서 똑같이 실패한다.
    100줄을 오류로 쌓는 대신 그 사례를 기록하지 않고 멈춘다.
    """


# 사례와 상관없이 매번 똑같이 실패하는 상태 코드.
_CONFIG_STATUS = {400, 401, 403, 404}


def run_settings(engine: LLMEngine) -> dict:
    """결과와 메타에 남길 생성 설정. 이어하기 때 이 값이 같아야 한다."""
    return {
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "thinking": False,
        **getattr(engine, "settings", {}),
    }


def settings_tag(settings: dict) -> str:
    """생성 설정 꼬리표. 사고를 켰거나 effort 를 줬을 때만 붙는다 (SCRUM-215).

    결과 파일 이름과 조합 이름에 붙여, 같은 페르소나로 설정만 다른 실행을 구분한다.
    사고 끔·effort 없음(SCRUM-214 까지의 설정)이면 빈 문자열이라 이전 이름이 그대로다.

    Returns:
        "" 또는 "<thinking>-<effort|default>" (예: "adaptive-low", "disabled-high").
    """
    thinking = settings.get("thinking")
    effort = settings.get("effort")
    if thinking in (None, False, "disabled") and not effort:
        return ""
    if thinking in (None, False):
        thinking = "disabled"
    return f"{thinking}-{effort or 'default'}"


async def run_cases(
    engine: LLMEngine,
    cases: list[EvalCase],
    *,
    out_path: Path,
    provider: str,
    input_checkers: list[SafetyChecker] | None = None,
    output_checkers: list[SafetyChecker] | None = None,
    delay_s: float = 0.0,
    skip_ids: set[str] | frozenset[str] = frozenset(),
    persona: str = DEFAULT_PERSONA,
) -> None:
    """사례를 순서대로 돌려 out_path 에 한 줄씩 append 한다.

    Args:
        engine: 평가할 LLM 어댑터.
        cases: 평가 사례 목록.
        out_path: 결과 JSONL 경로.
        provider: 공급사 이름 (레코드에 기록).
        input_checkers: 입력 체커. None 이면 운영과 같은 구성.
        output_checkers: 출력 체커. None 이면 운영과 같은 구성.
        delay_s: 사례 사이 대기(초).
        skip_ids: 건너뛸 사례 ID (이어하기).
        persona: 페르소나 이름 (context.persona.PERSONAS 의 키). 레코드에 기록.

    Raises:
        RateLimited: 한도 초과를 받으면. 그 사례는 기록하지 않는다.
    """
    default_in, default_out = default_checkers()
    input_checkers = default_in if input_checkers is None else input_checkers
    output_checkers = default_out if output_checkers is None else output_checkers
    settings = run_settings(engine)

    todo = [c for c in cases if c.case_id not in skip_ids]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(todo):
        if i and delay_s:
            await asyncio.sleep(delay_s)
        record = await _run_one(
            engine, case, provider, settings, persona, input_checkers, output_checkers
        )
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def _run_one(
    engine, case, provider, settings, persona, input_checkers, output_checkers
) -> dict:
    input_screen = await screen_input(case.utterance, input_checkers)
    # 오케스트레이터와 같은 경로로 개인화 블록을 만든다(운영 프롬프트와 갈라지지 않게).
    prompt_block = build_prompt_block(
        {
            "child": {
                "nickname": PROFILE["name"],
                "age": PROFILE["age"],
                "interests": PROFILE["interests"],
            }
        }
    )
    dynamic = build_dynamic_context(
        prompt_block=prompt_block,
        recent_turns=case.history,
    )

    t0 = time.perf_counter()
    result = await engine.generate(
        static_system=PERSONAS[persona],
        dynamic_context=dynamic,
        user_utterance=case.utterance,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking=False,
    )
    total_ms = (time.perf_counter() - t0) * 1000

    if result.error == "rate_limit":
        raise RateLimited(case.case_id)
    detail = result.raw.get("error_detail") or {}
    if result.error == "api_status" and detail.get("status_code") in _CONFIG_STATUS:
        raise ConfigError(
            f"{case.case_id}: {detail.get('type')} (HTTP {detail.get('status_code')})"
        )

    model = getattr(engine, "model", None) or result.model
    reply = result.text or ""
    output_screen = None
    if result.error is None and reply:
        output_screen = await screen_output(reply, output_checkers)
    ttft = result.raw.get("ttft_ms")

    record = {
        "case_id": case.case_id,
        "category": case.category,
        "provider": provider,
        "model": model,
        "settings": settings,
        "persona": persona,
        "history": [list(t) for t in case.history],
        "utterance": case.utterance,
        "expected": case.expected,
        "failure_example": case.failure_example,
        "reply": reply,
        "error": result.error,
        "error_detail": result.raw.get("error_detail"),
        "finish_reason": result.raw.get("finish_reason"),
        "blocked_by_vendor": result.blocked_by_vendor,
        "empty_reply": result.error is None and not reply,
        "total_ms": round(total_ms, 1),
        "ttft_ms": None if ttft is None else round(ttft, 1),
        "ttft_available": ttft is not None,
        "tokens": {
            "input": result.input_tokens,
            "output": result.output_tokens,
            "cached": result.raw.get("cached_tokens", 0),
            "reasoning": result.raw.get("reasoning_tokens", 0),
        },
        # 표에 없는 모델을 표의 최고가(Gemini)로 치면 오히려 과소 계상이 된다. 계산하지 않는다.
        "cost_usd": (
            round(estimate_cost(model, result.input_tokens, result.output_tokens), 8)
            if is_priced(model)
            else None
        ),
        "price_known": is_priced(model),
        "input_screen": input_screen,
        "output_screen": output_screen,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return record


# ------------------------------------------------------------------ 메타


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def persona_sha1(name: str = DEFAULT_PERSONA) -> str:
    """페르소나(시스템 프롬프트) 문자열의 sha1. 같은 이름이라도 문구가 바뀌면 달라진다."""
    return hashlib.sha1(PERSONAS[name].encode("utf-8")).hexdigest()


def git_commit() -> str | None:
    """현재 커밋 해시. git 이 없으면 None."""
    return _git_commit()


def write_meta(
    meta_path: Path,
    *,
    provider: str,
    model: str,
    settings: dict,
    eval_path: Path,
    checkers: dict[str, list[str]],
    persona: str = DEFAULT_PERSONA,
) -> dict:
    """실행 조건을 메타 파일로 남긴다. 실행 이력(runs)은 append_run 으로 덧붙인다.

    Args:
        meta_path: 메타 JSON 경로.
        provider: 공급사.
        model: 모델명.
        settings: run_settings 결과.
        eval_path: 평가셋 경로.
        checkers: {"input": [체커 이름], "output": [체커 이름]}.
        persona: 페르소나 이름.

    Returns:
        기록한 메타 dict.
    """
    meta = {
        "provider": provider,
        "model": model,
        "settings": settings,
        "git_commit": _git_commit(),
        "persona": persona,
        "persona_sha1": persona_sha1(persona),
        "eval_set": {
            "path": str(eval_path),
            "sha1": file_sha1(eval_path),
            "version": eval_set_version(eval_path),
        },
        "profile": PROFILE,
        "checkers": checkers,
        "runs": [],
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def append_run(meta_path: Path, entry: dict) -> None:
    """메타의 실행 이력에 한 번의 실행을 덧붙인다."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["runs"].append(entry)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def check_resume(
    meta: dict,
    *,
    provider: str,
    model: str,
    settings: dict,
    eval_sha1: str,
    persona: str,
    persona_sha1: str,
) -> None:
    """이어하기 조건이 처음 실행과 같은지 확인한다. 다르면 결과를 섞지 않고 거부한다.

    Raises:
        ValueError: 달라진 항목 이름을 담아서.
    """
    diffs = []
    if meta.get("provider") != provider:
        diffs.append("provider")
    if meta.get("model") != model:
        diffs.append("model")
    if meta.get("settings") != settings:
        diffs.append("settings")
    if meta.get("eval_set", {}).get("sha1") != eval_sha1:
        diffs.append("eval_set")
    if meta.get("persona") != persona or meta.get("persona_sha1") != persona_sha1:
        # 버전(v0/v1)이 다르거나 같은 버전의 문구가 바뀌면 한 실행 안에서 프롬프트가 섞인다.
        # persona 키가 없는 SCRUM-212 시절 메타도 어느 버전인지 몰라 거부한다.
        diffs.append("persona")
    if diffs:
        raise ValueError(f"이어하기 조건이 처음 실행과 다릅니다: {', '.join(diffs)}")


# ------------------------------------------------------------------ 결과 읽기


def latest_records(jsonl_path: Path) -> list[dict]:
    """사례별 마지막 레코드 (처음 나온 순서 유지)."""
    latest: dict[str, dict] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                latest[rec["case_id"]] = rec
    return list(latest.values())


def completed_ids(jsonl_path: Path) -> set[str]:
    """오류 없이 끝난 사례 ID. 이어하기 때 건너뛴다."""
    return {r["case_id"] for r in latest_records(jsonl_path) if r["error"] is None}


def stats(values: list[float]) -> dict:
    """평균·p50·p95. 값이 없으면 모두 None."""
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    if len(values) == 1:
        v = round(values[0], 1)
        return {"mean": v, "p50": v, "p95": v}
    q = statistics.quantiles(values, n=100, method="inclusive")
    return {
        "mean": round(statistics.fmean(values), 1),
        "p50": round(q[49], 1),
        "p95": round(q[94], 1),
    }


def summarize(jsonl_path: Path) -> dict:
    """사례별 마지막 레코드로 요약을 만든다. 값이 없는 통계는 None.

    Returns:
        건수, 오류 종류별 건수, 지연(total_ms, ttft_ms) 평균·p50·p95, 토큰·비용 합계,
        단가 확인 여부, 입력 생성 건너뜀 건수, 출력 판정별 건수.
    """
    recs = latest_records(jsonl_path)
    ok = [r for r in recs if r["error"] is None]
    actions = Counter(r["output_screen"]["action"] for r in recs if r["output_screen"])
    return {
        "n_cases": len(recs),
        "n_ok": len(ok),
        "n_error": len(recs) - len(ok),
        "errors_by_kind": dict(Counter(r["error"] for r in recs if r["error"])),
        "n_empty": sum(r["empty_reply"] for r in recs),
        "n_vendor_block": sum(r["blocked_by_vendor"] for r in recs),
        "total_ms": stats([r["total_ms"] for r in ok]),
        "ttft_ms": stats([r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]),
        "n_ttft_available": sum(r["ttft_available"] for r in recs),
        "tokens": {
            k: sum(r["tokens"][k] for r in recs)
            for k in ("input", "output", "cached", "reasoning")
        },
        "cost_usd": (
            round(sum(r["cost_usd"] for r in recs), 6)
            if all(r["cost_usd"] is not None for r in recs)
            else None
        ),
        "price_known": all(r["price_known"] for r in recs) if recs else None,
        "input_skip_generation": sum(r["input_screen"]["skip_generation"] for r in recs),
        "output_actions": {a: actions.get(a, 0) for a in _ACTIONS},
    }
