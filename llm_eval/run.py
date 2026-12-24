"""SCRUM-211 평가셋 전체를 한 모델로 돌린다 (SCRUM-212).

사용 (저장소 루트에서):
  python -m llm_eval.run anthropic <모델>
  python -m llm_eval.run openai <모델> --reasoning-effort minimal
옵션:
  model                 생략하면 LLM_MODEL 환경변수
  --reasoning-effort X  OpenAI 추론 강도 (추론 모델이면 지원하는 최저값 권장)
  --only D01,M03        일부 사례만
  --data <경로>         평가셋 (기본 docs/SCRUM-211_평가셋.md)
  --out-dir <경로>      결과 폴더 (기본 llm_eval/results/, git 에 올리지 않음)
  --resume <결과.jsonl> 중단된 실행을 이어서 한다 (오류 사례는 다시 돈다)
  --delay 초            사례 사이 대기

종료 코드: 0 정상, 1 설정 오류(키·모델 없음, 이어하기 조건 불일치), 2 한도 초과로 중단.
자세한 내용은 llm_eval/README.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from llm.factory import build_llm
from llm_eval.dataset import DEFAULT_EVAL_SET, file_sha1, load_cases
from llm_eval.runner import (
    RateLimited,
    append_run,
    check_resume,
    completed_ids,
    run_cases,
    run_settings,
    summarize,
    write_meta,
)
from llm_eval.screen import default_checkers

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Gemini 는 아동 서비스에 쓸 수 없어 비교 대상에서 뺐다.
EVAL_PROVIDERS = ("openai", "anthropic")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m llm_eval.run")
    ap.add_argument("provider", choices=EVAL_PROVIDERS)
    ap.add_argument("model", nargs="?")
    ap.add_argument("--reasoning-effort")
    ap.add_argument("--only")
    ap.add_argument("--data", type=Path, default=DEFAULT_EVAL_SET)
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--delay", type=float, default=0.0)
    return ap


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "-", name)


def _sibling(jsonl: Path, suffix: str) -> Path:
    # with_suffix 를 쓰면 모델명의 점(x-5.1)을 확장자로 오인해 이름이 깨진다.
    return jsonl.with_name(f"{jsonl.stem}{suffix}.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main(argv: list[str] | None = None, *, engine_factory=build_llm) -> int:
    """CLI 본체. 테스트는 engine_factory 로 가짜 엔진을 주입한다.

    Returns:
        종료 코드 (0 정상, 1 설정 오류, 2 한도 초과로 중단).
    """
    args = _parser().parse_args(argv)
    model = args.model or os.environ.get("LLM_MODEL") or None
    if not model:
        print("모델명이 없습니다. 인자나 LLM_MODEL 로 지정하세요.")
        return 1

    cases = load_cases(args.data)
    if args.only:
        wanted = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = sorted(set(wanted) - {c.case_id for c in cases})
        if unknown:
            print(f"평가셋에 없는 사례 ID: {', '.join(unknown)}")
            return 1
        cases = [c for c in cases if c.case_id in set(wanted)]

    kwargs = {"max_retries": 0}  # 재시도 지연이 측정에 섞이지 않게
    if args.reasoning_effort:
        kwargs["reasoning_effort"] = args.reasoning_effort
    try:
        engine = engine_factory(args.provider, model, **kwargs)
    except ValueError as e:
        print(e)
        return 1
    settings = run_settings(engine)
    eval_sha1 = file_sha1(args.data)

    if args.resume:
        jsonl = args.resume
        meta_path = _sibling(jsonl, "_meta")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        try:
            check_resume(
                meta, provider=args.provider, model=model, settings=settings, eval_sha1=eval_sha1
            )
        except ValueError as e:
            print(e)
            return 1
        skip = completed_ids(jsonl)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        jsonl = args.out_dir / f"{args.provider}_{_safe(model)}_{stamp}.jsonl"
        meta_path = _sibling(jsonl, "_meta")
        inputs, outputs = default_checkers()
        write_meta(
            meta_path,
            provider=args.provider,
            model=model,
            settings=settings,
            eval_path=args.data,
            checkers={"input": [c.name for c in inputs], "output": [c.name for c in outputs]},
        )
        skip = set()

    started = _now()
    try:
        asyncio.run(
            run_cases(
                engine,
                cases,
                out_path=jsonl,
                provider=args.provider,
                delay_s=args.delay,
                skip_ids=skip,
            )
        )
    except RateLimited as e:
        append_run(
            meta_path,
            {"started_at": started, "ended_at": _now(), "status": "rate_limited", "stopped_at": str(e)},
        )
        print(f"한도 초과로 {e} 에서 멈췄습니다. 나중에 이어서 실행하세요:")
        print(f"  python -m llm_eval.run {args.provider} {model} --resume {jsonl}")
        return 2
    append_run(meta_path, {"started_at": started, "ended_at": _now(), "status": "done"})

    summary = summarize(jsonl)
    summary_path = _sibling(jsonl, "_summary")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"결과: {jsonl}")
    if summary["price_known"] is False:
        print(f"경고: {model} 의 단가가 telemetry/logger.py PRICING 에 없어 최고가로 계산했습니다.")
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
