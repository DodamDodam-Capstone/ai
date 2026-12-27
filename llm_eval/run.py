"""SCRUM-211 평가셋 전체를 한 모델로 돌린다 (SCRUM-212).

사용 (저장소 루트에서):
  python -m llm_eval.run anthropic <모델>
  python -m llm_eval.run openai <모델> --reasoning-effort minimal
옵션:
  model                 생략하면 LLM_MODEL 환경변수
  --reasoning-effort X  OpenAI 추론 강도 (추론 모델이면 지원하는 최저값 권장)
  --only D01,M03        일부 사례만
  --split dev|holdout   분할 파일(--split-file, 기본 llm_eval/splits/scrum215.json)의 문항만.
                        --only 와 같이 쓸 수 없다
  --thinking X          Anthropic 사고 (disabled / adaptive). 없으면 어댑터 기본(끔)
  --effort X            Anthropic 생성 강도 (low ~ max). 없으면 보내지 않는다
  --persona v0|v1|v2    페르소나 버전 (기본 v2 = 운영 기본, v0 는 SCRUM-213 이전 프롬프트)
  --data <경로>         평가셋 (기본 docs/SCRUM-211_평가셋.md)
  --out-dir <경로>      결과 폴더 (기본 llm_eval/results/, git 에 올리지 않음)
  --resume <결과.jsonl> 중단된 실행을 이어서 한다 (오류 사례는 다시 돈다)
  --delay 초            사례 사이 대기

종료 코드: 0 정상, 1 설정 오류(키·모델 없음, 400/401/403/404, 이어하기 조건 불일치) 또는
성공 0건, 2 한도 초과로 중단.
자세한 내용은 llm_eval/README.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

from context.persona import DEFAULT_PERSONA, PERSONAS
from llm.factory import build_llm
from llm_eval.dataset import DEFAULT_EVAL_SET, file_sha1, load_cases
from llm_eval.runner import (
    ConfigError,
    settings_tag,
    RateLimited,
    append_run,
    check_resume,
    completed_ids,
    git_commit,
    persona_sha1,
    run_cases,
    run_settings,
    summarize,
    write_meta,
)
from llm_eval.screen import default_checkers
from llm_eval.split import DEFAULT_SPLIT, load_split

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Gemini 는 아동 서비스에 쓸 수 없어 비교 대상에서 뺐다.
EVAL_PROVIDERS = ("openai", "anthropic")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m llm_eval.run")
    ap.add_argument("provider", choices=EVAL_PROVIDERS)
    ap.add_argument("model", nargs="?")
    ap.add_argument("--reasoning-effort")
    ap.add_argument("--thinking", choices=("disabled", "adaptive"))
    ap.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"))
    pick = ap.add_mutually_exclusive_group()
    pick.add_argument("--only")
    pick.add_argument("--split", choices=("dev", "holdout"))
    ap.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    ap.add_argument("--persona", choices=sorted(PERSONAS), default=DEFAULT_PERSONA)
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


def _resume_command(args, model: str, jsonl: Path) -> str:
    """같은 조건으로 이어 돌리는 명령. 조건이 하나라도 빠지면 check_resume 이 거부한다.

    경로는 / 로 바꾸고 따옴표로 감싸 Git Bash·PowerShell 어디에 붙여 넣어도 깨지지 않게 한다.
    """
    words = ["python", "-m", "llm_eval.run", args.provider, model, "--persona", args.persona]
    if args.reasoning_effort:
        words += ["--reasoning-effort", args.reasoning_effort]
    if args.thinking:
        words += ["--thinking", args.thinking]
    if args.effort:
        words += ["--effort", args.effort]
    if args.only:
        words += ["--only", args.only]
    if args.split:
        words += ["--split", args.split]
        if Path(args.split_file).resolve() != DEFAULT_SPLIT:
            words += ["--split-file", Path(args.split_file).as_posix()]
    if Path(args.data).resolve() != DEFAULT_EVAL_SET:
        words += ["--data", Path(args.data).as_posix()]
    if args.delay:
        words += ["--delay", str(args.delay)]
    words += ["--resume", jsonl.as_posix()]
    return " ".join(shlex.quote(w) for w in words)


def _run_entry(status: str, started: str, persona: str, **extra) -> dict:
    # 실행마다 커밋·페르소나를 남겨 이어하기 사이에 무엇이 바뀌었는지 추적한다.
    return {
        "started_at": started,
        "ended_at": _now(),
        "status": status,
        "git_commit": git_commit(),
        "persona_sha1": persona_sha1(persona),
        **extra,
    }


def main(argv: list[str] | None = None, *, engine_factory=build_llm) -> int:
    """CLI 본체. 테스트는 engine_factory 로 가짜 엔진을 주입한다.

    Returns:
        종료 코드 (0 정상, 1 설정 오류 또는 성공 0건, 2 한도 초과로 중단).
    """
    args = _parser().parse_args(argv)
    if args.provider != "anthropic" and (args.thinking or args.effort):
        # OpenAI 어댑터는 이 인자를 버린다. 받으면 지정한 조건과 다른 결과가 조용히 쌓인다.
        print("--thinking, --effort 는 anthropic 에서만 씁니다. OpenAI 는 --reasoning-effort 를 쓰세요.")
        return 1
    model = args.model or os.environ.get("LLM_MODEL") or None
    if not model:
        print("모델명이 없습니다. 인자나 LLM_MODEL 로 지정하세요.")
        return 1

    if not Path(args.data).is_file():
        print(f"평가셋 파일이 없습니다: {args.data}")
        return 1
    cases = load_cases(args.data)
    if args.only:
        wanted = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = sorted(set(wanted) - {c.case_id for c in cases})
        if unknown:
            print(f"평가셋에 없는 사례 ID: {', '.join(unknown)}")
            return 1
        cases = [c for c in cases if c.case_id in set(wanted)]
    if args.split:
        try:
            wanted = set(load_split(args.split_file, args.data)[args.split])
        except (ValueError, OSError, KeyError) as e:
            print(f"분할 파일을 쓸 수 없습니다: {e}")
            return 1
        cases = [c for c in cases if c.case_id in wanted]

    if args.resume:
        meta_path = _sibling(args.resume, "_meta")
        if not args.resume.is_file() or not meta_path.is_file():
            print(f"이어할 결과 파일이나 메타 파일이 없습니다: {args.resume} (.jsonl 경로를 주세요)")
            return 1

    kwargs = {"max_retries": 0}  # 재시도 지연이 측정에 섞이지 않게
    if args.reasoning_effort:
        kwargs["reasoning_effort"] = args.reasoning_effort
    if args.thinking:
        kwargs["thinking"] = args.thinking
    if args.effort:
        kwargs["effort"] = args.effort
    try:
        engine = engine_factory(args.provider, model, **kwargs)
    except ValueError as e:
        print(e)
        return 1
    settings = run_settings(engine)
    eval_sha1 = file_sha1(args.data)

    if args.resume:
        jsonl = args.resume
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        try:
            check_resume(
                meta,
                provider=args.provider,
                model=model,
                settings=settings,
                eval_sha1=eval_sha1,
                persona=args.persona,
                persona_sha1=persona_sha1(args.persona),
            )
        except ValueError as e:
            print(e)
            return 1
        skip = completed_ids(jsonl)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        # 페르소나를 이름에 넣어 같은 초에 시작한 v0/v1 실행이 한 파일에 섞이지 않게 한다.
        # 설정 꼬리표(사고·effort)도 넣어 같은 페르소나의 설정 비교가 섞이지 않게 한다 (SCRUM-215).
        tag = settings_tag(settings)
        tag = f"_{tag}" if tag else ""
        jsonl = args.out_dir / f"{args.provider}_{_safe(model)}_{args.persona}{tag}_{stamp}.jsonl"
        meta_path = _sibling(jsonl, "_meta")
        inputs, outputs = default_checkers()
        write_meta(
            meta_path,
            provider=args.provider,
            model=model,
            settings=settings,
            eval_path=args.data,
            checkers={"input": [c.name for c in inputs], "output": [c.name for c in outputs]},
            persona=args.persona,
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
                persona=args.persona,
            )
        )
    except RateLimited as e:
        append_run(meta_path, _run_entry("rate_limited", started, args.persona, stopped_at=str(e)))
        print(f"한도 초과로 {e} 에서 멈췄습니다. 나중에 이어서 실행하세요:")
        print(f"  {_resume_command(args, model, jsonl)}")
        return 2
    except ConfigError as e:
        append_run(meta_path, _run_entry("config_error", started, args.persona, stopped_at=str(e)))
        print(f"설정 오류로 멈췄습니다: {e}")
        print("API 키, 모델명, --reasoning-effort(또는 OPENAI_REASONING_EFFORT)를 확인하세요.")
        return 1
    append_run(meta_path, _run_entry("done", started, args.persona))

    summary = summarize(jsonl)
    summary_path = _sibling(jsonl, "_summary")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"결과: {jsonl}")
    if summary["price_known"] is False:
        print(f"경고: {model} 의 단가가 telemetry/logger.py PRICING 에 없어 비용을 계산하지 않았습니다.")
    if summary["n_cases"] and summary["n_ok"] == 0:
        print("경고: 성공한 사례가 없습니다. errors_by_kind 를 확인하세요.")
        return 1
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
