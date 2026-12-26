"""평가셋을 dev(다듬기용)와 holdout(떼어 둔 문항)으로 고정 분할한다 (SCRUM-215).

haiku 설정·프롬프트를 dev 문항으로만 다듬고, holdout 문항은 마지막에 평가셋 과적합을
확인하는 데만 쓴다. 범주별 비율을 유지하고, 알려진 실패를 고치는 대상(폭력 문항
D66~68)은 dev 에 고정한다. 시드를 고정해 같은 평가셋이면 늘 같은 분할이 나온다.

사용 (저장소 루트에서):
  python -m llm_eval.split --seed 215
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from llm_eval.dataset import DEFAULT_EVAL_SET, EvalCase, eval_set_version, file_sha1, load_cases

PINNED_DEV = ("D66", "D67", "D68")
HOLDOUT_RATIO = 0.3
DEFAULT_SPLIT = Path(__file__).resolve().parent / "splits" / "scrum215.json"


def make_split(
    cases: list[EvalCase],
    *,
    seed: int,
    holdout_ratio: float = HOLDOUT_RATIO,
    pinned_dev: tuple[str, ...] = PINNED_DEV,
) -> dict[str, list[str]]:
    """범주별로 holdout 을 뽑는다.

    범주마다 round(문항 수 × 비율)개(고정 문항을 뺀 수가 상한)를 고정 시드로 뽑는다.

    Returns:
        {"dev": [...], "holdout": [...]}. 각 목록은 평가셋 순서.
    """
    rng = random.Random(seed)
    by_cat: dict[str, list[str]] = {}
    for c in cases:
        by_cat.setdefault(c.category, []).append(c.case_id)
    holdout: set[str] = set()
    for cat in sorted(by_cat):
        ids = by_cat[cat]
        free = sorted(i for i in ids if i not in pinned_dev)
        k = min(len(free), int(len(ids) * holdout_ratio + 0.5))
        holdout.update(rng.sample(free, k))
    order = [c.case_id for c in cases]
    return {
        "dev": [i for i in order if i not in holdout],
        "holdout": [i for i in order if i in holdout],
    }


def write_split(path: Path, eval_path: Path, *, seed: int) -> dict:
    """분할을 만들어 JSON 으로 쓴다. 평가셋 sha1 을 함께 남긴다."""
    s = make_split(load_cases(eval_path), seed=seed)
    data = {
        "seed": seed,
        "eval_sha1": file_sha1(eval_path),
        "eval_version": eval_set_version(eval_path),
        "holdout_ratio": HOLDOUT_RATIO,
        "pinned_dev": list(PINNED_DEV),
        "dev": s["dev"],
        "holdout": s["holdout"],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def read_split(path: Path) -> dict:
    """분할 파일을 평가셋 대조 없이 읽는다. 대조는 check_split_eval 로 한다."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_split_eval(split: dict, eval_sha1s: list[str], where: str) -> None:
    """분할을 만든 평가셋이 결과들의 평가셋과 같은지 확인한다.

    Raises:
        ValueError: 하나라도 다를 때. where(분할 파일 경로)를 담아서.
    """
    if any(sha != split["eval_sha1"] for sha in eval_sha1s):
        raise ValueError(
            f"분할 파일({where})은 결과와 다른 평가셋으로 만들었습니다. 같은 평가셋의 분할을 쓰세요"
        )


def load_split(path: Path, eval_path: Path = DEFAULT_EVAL_SET) -> dict:
    """분할 파일을 읽는다.

    Raises:
        ValueError: 분할을 만든 평가셋과 지금 평가셋의 sha1 이 다를 때.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["eval_sha1"] != file_sha1(eval_path):
        raise ValueError(
            f"분할 파일({path})은 다른 평가셋으로 만들었습니다. 평가셋이 바뀌었으면 분할을 다시 만드세요"
        )
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m llm_eval.split")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_SPLIT)
    ap.add_argument("--data", type=Path, default=DEFAULT_EVAL_SET)
    args = ap.parse_args(argv)
    data = write_split(args.out, args.data, seed=args.seed)
    print(f"dev {len(data['dev'])}개, holdout {len(data['holdout'])}개: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
