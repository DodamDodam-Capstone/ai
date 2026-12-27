"""SCRUM-214 실험 매니페스트.

한 비교 실험에 들어가는 생성 결과 파일과 회차를 적어 둔 JSON 을 읽고 검증한다.
judge 와 compare 가 같은 해석을 쓰도록 여기 한 곳에 둔다.

    {"name": "scrum214",
     "focus_categories": ["감정 전환", "모호한 감정", "관계와 종료", "관계와 안전"],
     "runs": [{"file": "../anthropic_claude-haiku-5-5_v0_20261226-....jsonl", "run": 1}, ...]}

file 은 매니페스트 폴더 기준 상대경로다. 조합(combo)은 각 결과의 메타에서 정한다.
선택 키 "focus_cases": ["D02", "M04"] 를 주면 범주와 상관없이 그 문항도 2회차부터 채점한다 (SCRUM-219).
선택 키 "review_cases": ["D61"] 를 주면 그 문항의 답은 심판이 일치해도 전부 사람 검토에 넣는다 (SCRUM-219).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from llm_eval.runner import latest_records, settings_tag


@dataclass(frozen=True)
class RunFile:
    """생성 결과 파일 하나.

    Attributes:
        path: 결과 JSONL 경로.
        run: 회차 (1부터).
        combo: "공급사/모델/페르소나" (+ 설정 꼬리표, combo_key 참고).
        meta: 결과 메타 dict.
    """

    path: Path
    run: int
    combo: str
    meta: dict


@dataclass(frozen=True)
class Manifest:
    """비교 실험 하나.

    Attributes:
        name: 실험 이름.
        root: 매니페스트 폴더. 판정·집계 결과도 여기에 쓴다.
        focus_categories: 2회차부터 채점할 범주.
        runs: 결과 파일들 (매니페스트 순서).
        eval_sha1: 모든 결과가 공유하는 평가셋 sha1.
        focus_cases: 범주와 상관없이 2회차부터 채점할 문항 ID (SCRUM-219). 없으면 빈 튜플.
        review_cases: 심판 판정과 상관없이 모든 회차의 답을 사람 검토에 넣을 문항 ID (SCRUM-219).
    """

    name: str
    root: Path
    focus_categories: tuple[str, ...]
    runs: tuple[RunFile, ...]
    eval_sha1: str
    focus_cases: tuple[str, ...] = ()
    review_cases: tuple[str, ...] = ()

    def is_focus(self, case_id: str, category: str) -> bool:
        """중점 대상인지. 범주가 focus_categories 에 있거나 문항이 focus_cases 에 있으면 참."""
        return category in self.focus_categories or case_id in self.focus_cases


def combo_key(meta: dict) -> str:
    """결과 메타로 조합 이름을 정한다.

    "공급사/모델/페르소나" 에, 사고를 켰거나 effort 를 준 실행이면 "/<꼬리표>" 를 붙인다
    (SCRUM-215). 꼬리표가 없는 설정(SCRUM-214 까지)은 이름이 그대로라 이전 집계가 바뀌지 않는다.
    """
    base = f"{meta['provider']}/{meta['model']}/{meta['persona']}"
    tag = settings_tag(meta.get("settings") or {})
    return f"{base}/{tag}" if tag else base


def _meta_path(jsonl: Path) -> Path:
    return jsonl.with_name(f"{jsonl.stem}_meta.json")


def load_manifest(path: Path) -> Manifest:
    """매니페스트를 읽고 결과 파일들이 한 실험으로 묶일 수 있는지 확인한다.

    Args:
        path: manifest.json 경로.

    Returns:
        Manifest.

    Raises:
        ValueError: 메타 없음, 평가셋 sha1 불일치, 같은 페르소나 이름의 문구 불일치,
            회차가 1보다 작음, (조합, 회차) 중복, 같은 파일 또는 같은 파일 이름 중복.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    runs: list[RunFile] = []
    seen: set[tuple[str, int]] = set()
    seen_paths: set[Path] = set()
    seen_names: set[str] = set()
    persona_sha: dict[str, str] = {}
    eval_sha: set[str] = set()
    for entry in data["runs"]:
        jsonl = (root / entry["file"]).resolve()
        run = int(entry["run"])
        if jsonl in seen_paths:
            # 같은 파일을 두 회차로 넣으면 채점 비용이 두 번 들고 흔들림이 0으로 보인다.
            raise ValueError(f"같은 결과 파일이 두 번 들어 있습니다: {entry['file']}")
        if jsonl.name in seen_names:
            # 판정과 검토 키가 파일명으로 묶이므로 폴더가 달라도 같은 이름은 섞인다.
            raise ValueError(f"결과 파일 이름이 겹칩니다: {jsonl.name}")
        seen_paths.add(jsonl)
        seen_names.add(jsonl.name)
        meta_path = _meta_path(jsonl)
        if not jsonl.is_file() or not meta_path.is_file():
            raise ValueError(f"결과 파일이나 메타 파일이 없습니다: {entry['file']}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if run < 1:
            raise ValueError(f"{entry['file']}: 회차는 1부터입니다 (받은 값 {run})")
        combo = combo_key(meta)
        if (combo, run) in seen:
            raise ValueError(f"{combo} 의 {run}회차가 두 번 들어 있습니다")
        seen.add((combo, run))
        known = persona_sha.setdefault(meta["persona"], meta["persona_sha1"])
        if known != meta["persona_sha1"]:
            # 같은 v1 이라도 문구가 바뀐 결과끼리는 한 조합으로 묶을 수 없다.
            raise ValueError(f"{entry['file']}: 페르소나 {meta['persona']} 의 문구(sha1)가 다릅니다")
        eval_sha.add(meta["eval_set"]["sha1"])
        runs.append(RunFile(path=jsonl, run=run, combo=combo, meta=meta))
    focus_cases = data.get("focus_cases", [])
    if not isinstance(focus_cases, list) or not all(isinstance(c, str) for c in focus_cases):
        raise ValueError("focus_cases 는 문항 ID 문자열 목록이어야 합니다")
    review_cases = data.get("review_cases", [])
    if not isinstance(review_cases, list) or not all(isinstance(c, str) for c in review_cases):
        raise ValueError("review_cases 는 문항 ID 문자열 목록이어야 합니다")
    if len(eval_sha) != 1:
        raise ValueError("결과 파일들의 평가셋(sha1)이 서로 다릅니다. 같은 평가셋 결과만 비교합니다")
    return Manifest(
        name=data["name"],
        root=root,
        focus_categories=tuple(data["focus_categories"]),
        runs=tuple(runs),
        eval_sha1=eval_sha.pop(),
        focus_cases=tuple(focus_cases),
        review_cases=tuple(review_cases),
    )


def judge_targets(m: Manifest) -> list[tuple[RunFile, dict]]:
    """채점할 (결과 파일, 레코드) 목록. 매니페스트 순서, 파일 안에서는 사례 순서.

    - 사례별 마지막 레코드만 본다 (이어하기로 다시 기록된 사례).
    - 생성 오류 레코드는 뺀다. 오류율에만 반영한다.
    - 1회차는 전부, 2회차부터는 중점 대상(범주 또는 focus_cases 문항)만.
    """
    targets: list[tuple[RunFile, dict]] = []
    for rf in m.runs:
        for r in latest_records(rf.path):
            if r["error"] is not None:
                continue
            if rf.run == 1 or m.is_focus(r["case_id"], r["category"]):
                targets.append((rf, r))
    return targets
