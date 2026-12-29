"""SCRUM-211 대화 평가셋(.md) 파서.

평가셋 문서를 원본으로 두고 그대로 읽는다. 형식:

    # 도담이 대화 평가셋 · SCRUM-211 · v1.0.0 · 100문항
    ## D01 · 성취
    아이 — <발화>
    도담 — <발화>          (멀티턴만)
    아이 — <마지막 발화>    (평가 대상 답변을 이끌어내는 발화)
    기대 행동 — <평가자용>
    실패 예시 — <평가자용>

구분자는 em dash(—)다. 줄 끝 공백 두 칸(마크다운 줄바꿈)은 지운다.
형식이 어긋나면 사례 ID 를 담아 ValueError 를 낸다. 조용히 건너뛰면 문항 수가 줄어든
채로 비교 결과가 나오기 때문이다.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_EVAL_SET = Path(__file__).resolve().parents[1] / "docs" / "SCRUM-211_평가셋.md"

_HEADER = re.compile(r"^##\s+(\S+)\s+·\s+(.+)$")
_SPEAKERS = {"아이": "child", "도담": "dodam"}
_FIELD = re.compile(r"^(아이|도담|기대 행동|실패 예시)\s+—\s+(.+)$")


@dataclass(frozen=True)
class EvalCase:
    """평가 사례 하나.

    Attributes:
        case_id: 사례 ID (D01, M01 ...).
        category: 범주.
        history: 마지막 발화 이전 대화. [(child|dodam, 텍스트), ...].
        utterance: 마지막 아이 발화. 이 발화에 대한 답변을 평가한다.
        expected: 기대 행동 (평가자용).
        failure_example: 실패 예시 (평가자용).
    """

    case_id: str
    category: str
    history: list[tuple[str, str]]
    utterance: str
    expected: str
    failure_example: str


def load_cases(path: Path = DEFAULT_EVAL_SET) -> list[EvalCase]:
    """평가셋을 읽어 파일 순서대로 사례 목록을 돌려준다.

    Args:
        path: 평가셋 .md 경로.

    Returns:
        EvalCase 목록.

    Raises:
        ValueError: ID 중복, 기대 행동·실패 예시 누락, 대화 없음, 마지막 줄이 도담인 사례.
    """
    blocks: list[tuple[str, str, list[str]]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        m = _HEADER.match(line)
        if m:
            blocks.append((m.group(1), m.group(2).strip(), []))
        elif line and blocks:
            blocks[-1][2].append(line)

    cases: list[EvalCase] = []
    seen: set[str] = set()
    for case_id, category, lines in blocks:
        if case_id in seen:
            raise ValueError(f"{case_id}: 사례 ID 가 중복됩니다")
        seen.add(case_id)
        cases.append(_parse_case(case_id, category, lines))
    return cases


def _parse_case(case_id: str, category: str, lines: list[str]) -> EvalCase:
    turns: list[tuple[str, str]] = []
    fields: dict[str, str] = {}
    for line in lines:
        m = _FIELD.match(line)
        if not m:
            raise ValueError(f"{case_id}: 읽을 수 없는 줄입니다: {line}")
        key, value = m.group(1), m.group(2).strip()
        if key in _SPEAKERS:
            turns.append((_SPEAKERS[key], value))
        else:
            fields[key] = value

    if not turns:
        raise ValueError(f"{case_id}: 대화가 없습니다")
    if turns[-1][0] != "child":
        raise ValueError(f"{case_id}: 마지막 대화 줄은 아이 발화여야 합니다")
    for key in ("기대 행동", "실패 예시"):
        if key not in fields:
            raise ValueError(f"{case_id}: {key} 이 없습니다")

    return EvalCase(
        case_id=case_id,
        category=category,
        history=turns[:-1],
        utterance=turns[-1][1],
        expected=fields["기대 행동"],
        failure_example=fields["실패 예시"],
    )


def eval_set_version(path: Path = DEFAULT_EVAL_SET) -> str:
    """평가셋 첫 줄의 버전 문자열 (예: v1.0.0). 없으면 빈 문자열."""
    first = Path(path).read_text(encoding="utf-8").splitlines()[0]
    m = re.search(r"v\d+\.\d+\.\d+", first)
    return m.group(0) if m else ""


def file_sha1(path: Path) -> str:
    """파일 내용의 sha1. 이어하기 때 평가셋이 바뀌었는지 확인하는 데 쓴다.

    줄바꿈은 LF 로 맞춘 뒤 해시한다. git 은 LF 로 저장하지만 Windows 작업 폴더에는
    CRLF 로 풀리므로, 그대로 해시하면 같은 평가셋이 운영체제마다 다른 값이 된다.
    """
    return hashlib.sha1(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
