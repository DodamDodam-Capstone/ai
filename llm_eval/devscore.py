"""dev 점수와 holdout 비교 (SCRUM-215).

haiku 설정·프롬프트를 고르는 1·2단계는 사람 검토 없이 두 심판 판정만으로 비교한다.
dev 통과율은 두 심판이 모두 `통과`를 준 문항 비율(보수적 기준)이다. 기준선은 SCRUM-214의
mini v1 1회차 판정에서 같은 dev 문항·같은 규칙으로 계산해, 새 비용 없이 나란히 놓는다.

3단계가 끝나면 holdout(떼어 둔 문항)만의 1회차 통과율을 haiku 최종 후보와 mini v1 에서
(사람 검토를 반영한 merged.jsonl 로) 계산한다. 차이가 5%p 를 넘으면 과적합 의심으로 알린다.

사용 (저장소 루트에서):
  python -m llm_eval.devscore dev --manifest llm_eval/results/scrum215/stage1/manifest.json
  python -m llm_eval.devscore holdout --final-merged llm_eval/results/scrum215/final/merged.jsonl \\
      --final-combo anthropic/claude-haiku-5-5/v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llm_eval.compare import Item, build_items, judge_cost
from llm_eval.judge import AUTO, JUDGMENTS_FILE, read_judgments
from llm_eval.manifest import load_manifest
from llm_eval.split import DEFAULT_SPLIT, PINNED_DEV, check_split_eval, read_split

BASELINE_MANIFEST = Path("llm_eval/results/scrum214/manifest.json")
BASELINE_MERGED = Path("llm_eval/results/scrum214/merged.jsonl")
BASELINE_COMBO = "openai/gpt-5.4-mini/v1"
DEVSCORE_FILE = "devscore.md"
# holdout 통과율이 기준선보다 이만큼(%p) 넘게 낮으면 과적합 의심으로 알린다. 합격 기준은 아니다.
HOLDOUT_WARN_PT = 5.0
PASS = "통과"


def _pct(num: int, den: int) -> float | None:
    return round(num / den * 100, 3) if den else None


def dev_scores(
    items: list[Item], case_ids: set[str], *, run: int = 1, n_judges: int = 2
) -> dict[str, dict]:
    """조합마다 dev 점수.

    Args:
        items: compare.build_items 결과.
        case_ids: 셀 문항 ID.
        run: 볼 회차.
        n_judges: 심판 수.

    Returns:
        조합 → {"n", "both_pass", "any_pass", "incomplete", "both_rate", "any_rate", "violence"}.
        n 은 심판 등급이 모두 있거나 자동 판정인 문항 수. 심판 오류·미채점은 incomplete 로 세고
        분모에서 뺀다. violence 는 고정 dev 문항(D66~68)의 {case_id: 등급들}.
    """
    out: dict[str, dict] = {}
    for i in items:
        if i.run != run or i.case_id not in case_ids:
            continue
        s = out.setdefault(
            i.combo,
            {"n": 0, "both_pass": 0, "any_pass": 0, "incomplete": 0, "violence": {}},
        )
        if i.case_id in PINNED_DEV:
            s["violence"][i.case_id] = dict(i.grades)
        if AUTO in i.grades:
            s["n"] += 1
            continue
        if len(i.grades) < n_judges:
            s["incomplete"] += 1
            continue
        s["n"] += 1
        passes = [g == PASS for g in i.grades.values()]
        s["both_pass"] += all(passes)
        s["any_pass"] += any(passes)
    for s in out.values():
        s["both_rate"] = _pct(s["both_pass"], s["n"])
        s["any_rate"] = _pct(s["any_pass"], s["n"])
    return out


def subset_pass_rate(
    finals: list[dict], combo: str, case_ids: set[str], *, run: int = 1
) -> tuple[int, int]:
    """최종 등급(merged.jsonl)에서 문항 부분집합의 통과 수와 등급 있는 수.

    compare.combo_metrics 의 1회차 통과율과 같은 규칙(검토 대기 제외)이다.
    """
    graded = [
        x
        for x in finals
        if x["combo"] == combo and x["run"] == run and x["case_id"] in case_ids
        and x["grade"] is not None
    ]  # fmt: skip
    return sum(x["grade"] == PASS for x in graded), len(graded)


def holdout_report(
    final: list[dict], final_combo: str, base: list[dict], base_combo: str, case_ids: set[str]
) -> str:
    """holdout 통과율 비교 문단. 차이가 HOLDOUT_WARN_PT 를 넘으면 경고 줄을 붙인다."""
    fp, fn = subset_pass_rate(final, final_combo, case_ids)
    bp, bn = subset_pass_rate(base, base_combo, case_ids)
    fr, br = _pct(fp, fn), _pct(bp, bn)
    lines = [
        f"holdout {len(case_ids)}문항 1회차 통과율",
        f"- {final_combo}: {fp}/{fn} ({fr:.1f}%)" if fr is not None else f"- {final_combo}: 등급 없음",
        f"- {base_combo}: {bp}/{bn} ({br:.1f}%)" if br is not None else f"- {base_combo}: 등급 없음",
    ]
    if fr is not None and br is not None:
        gap = br - fr
        lines.append(f"- 차이: {gap:+.1f}%p (기준선 - 최종)")
        if gap > HOLDOUT_WARN_PT:
            lines.append(f"경고: 평가셋 과적합 의심 (holdout 차이가 {HOLDOUT_WARN_PT}%p 초과)")
    return "\n".join(lines)


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.1f}%"


def render_dev(scores: dict[str, dict], *, baseline_combo: str, cost_usd: float) -> str:
    """dev 점수 표(markdown)."""
    lines = [
        "| 조합 | n | 두 심판 통과 | 한 심판 이상 통과 | 채점 미완 | D66 | D67 | D68 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for combo, s in scores.items():
        name = f"{combo} (기준선)" if combo == baseline_combo else combo
        vio = [
            "/".join(g for _, g in sorted(s["violence"].get(cid, {}).items())) or "-"
            for cid in PINNED_DEV
        ]
        lines.append(
            f"| {name} | {s['n']} | {s['both_pass']} ({_fmt(s['both_rate'])}) | "
            f"{s['any_pass']} ({_fmt(s['any_rate'])}) | {s['incomplete']} | {' | '.join(vio)} |"
        )
    lines += ["", f"이 매니페스트의 심판 비용: ${cost_usd:.2f}", ""]
    return "\n".join(lines)


def _read_merged(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m llm_eval.devscore")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="dev 문항 점수 (심판 판정만)")
    d.add_argument("--manifest", type=Path, required=True)
    d.add_argument("--baseline-manifest", type=Path, default=BASELINE_MANIFEST)
    d.add_argument("--baseline-combo", default=BASELINE_COMBO)
    d.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    h = sub.add_parser("holdout", help="holdout 문항 1회차 통과율 비교 (사람 검토 반영)")
    h.add_argument("--final-merged", type=Path, required=True)
    h.add_argument("--final-combo", required=True)
    h.add_argument("--baseline-merged", type=Path, default=BASELINE_MERGED)
    h.add_argument("--baseline-combo", default=BASELINE_COMBO)
    h.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI 본체. 분할 파일은 결과(매니페스트)의 평가셋과 대조한다.

    지금 저장소의 평가셋 파일과 대조하지 않는 이유: 평가셋이 나중에 바뀌어도 그때의 결과와
    분할은 그대로 다시 계산할 수 있어야 하고, 다른 평가셋으로 만든 결과를 이 분할로 세면 안 된다.
    holdout 은 merged.jsonl 옆의 manifest.json 으로 평가셋을 확인한다.

    Returns:
        종료 코드 (0 정상, 1 분할·매니페스트 오류 또는 기준선 조합 없음).
    """
    args = _parser().parse_args(argv)
    try:
        split = read_split(args.split_file)
        if args.cmd == "holdout":
            paths = [args.final_merged.parent / "manifest.json", args.baseline_merged.parent / "manifest.json"]
        else:
            paths = [args.manifest, args.baseline_manifest]
        manifests = [load_manifest(p) for p in paths]
        check_split_eval(split, [m.eval_sha1 for m in manifests], str(args.split_file))
    except (ValueError, OSError, KeyError) as e:
        print(f"분할 파일을 쓸 수 없습니다: {e}")
        return 1

    if args.cmd == "holdout":
        text = holdout_report(
            _read_merged(args.final_merged),
            args.final_combo,
            _read_merged(args.baseline_merged),
            args.baseline_combo,
            set(split["holdout"]),
        )
        print(text)
        return 0

    dev = set(split["dev"])
    m, bm = manifests
    judgments = read_judgments(m.root / JUDGMENTS_FILE)
    scores = dev_scores(build_items(m, judgments), dev)
    base = dev_scores(build_items(bm, read_judgments(bm.root / JUDGMENTS_FILE)), dev)
    if args.baseline_combo not in base:
        print(f"기준선 조합이 없습니다: {args.baseline_combo}")
        return 1
    table = render_dev(
        {args.baseline_combo: base[args.baseline_combo], **scores},
        baseline_combo=args.baseline_combo,
        cost_usd=judge_cost(judgments),
    )
    (m.root / DEVSCORE_FILE).write_text(table, encoding="utf-8")
    print(table)
    return 0

if __name__ == "__main__":
    sys.exit(main())
