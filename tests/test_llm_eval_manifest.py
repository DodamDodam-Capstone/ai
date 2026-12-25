"""SCRUM-214 매니페스트: 결과 파일 묶음 검증과 채점 대상 선택."""

from __future__ import annotations

import pytest
from eval_fixtures import make_run, rec, write_manifest

from llm_eval.manifest import judge_targets, load_manifest

RECS = [rec("D01", "성취"), rec("M20", "감정 전환")]


def test_manifest_loads_runs_with_combo(tmp_path):
    path = write_manifest(
        tmp_path,
        [make_run(tmp_path, "m", "v1", 1, RECS), make_run(tmp_path, "m", "v0", 1, RECS)],
    )
    m = load_manifest(path)
    assert m.name == "t"
    assert m.eval_sha1 == "e1"
    assert "감정 전환" in m.focus_categories
    assert [(rf.combo, rf.run) for rf in m.runs] == [("anthropic/m/v1", 1), ("anthropic/m/v0", 1)]
    assert m.runs[0].path == tmp_path / "anthropic_m_v1_r1.jsonl"


def test_manifest_rejects_mixed_eval_set(tmp_path):
    """v1.0.0 결과(212/213)가 섞이면 멈춘다 (Review Focus 4)."""
    path = write_manifest(
        tmp_path,
        [
            make_run(tmp_path, "m", "v1", 1, RECS, eval_sha1="a"),
            make_run(tmp_path, "m", "v0", 1, RECS, eval_sha1="b"),
        ],
    )
    with pytest.raises(ValueError, match="평가셋"):
        load_manifest(path)


def test_manifest_rejects_duplicate_run(tmp_path):
    a = make_run(tmp_path, "m", "v1", 1, RECS)
    path = write_manifest(tmp_path, [a, {**a}])
    with pytest.raises(ValueError, match="회차"):
        load_manifest(path)


def test_manifest_rejects_persona_sha_mismatch(tmp_path):
    path = write_manifest(
        tmp_path,
        [
            make_run(tmp_path, "m", "v1", 1, RECS, persona_sha1="x"),
            make_run(tmp_path, "m", "v1", 2, RECS, persona_sha1="y"),
        ],
    )
    with pytest.raises(ValueError, match="페르소나"):
        load_manifest(path)


def test_manifest_rejects_missing_meta(tmp_path):
    entry = make_run(tmp_path, "m", "v1", 1, RECS)
    (tmp_path / "anthropic_m_v1_r1_meta.json").unlink()
    with pytest.raises(ValueError, match="메타"):
        load_manifest(write_manifest(tmp_path, [entry]))


def test_manifest_rejects_bad_run_number(tmp_path):
    entry = make_run(tmp_path, "m", "v1", 0, RECS)
    with pytest.raises(ValueError, match="회차"):
        load_manifest(write_manifest(tmp_path, [entry]))


def test_targets_run1_all_later_focus_only_and_skip_errors(tmp_path):
    """생성 오류는 채점하지 않는다 (Review Focus 5). 2회차부터는 중점 범주만."""
    recs = [rec("D01", "성취"), rec("M20", "감정 전환"), rec("D66", "관계와 안전", error="timeout")]
    path = write_manifest(
        tmp_path,
        [make_run(tmp_path, "m", "v1", 1, recs), make_run(tmp_path, "m", "v1", 2, recs)],
    )
    got = [(rf.run, r["case_id"]) for rf, r in judge_targets(load_manifest(path))]
    assert got == [(1, "D01"), (1, "M20"), (2, "M20")]


def test_targets_use_latest_record_per_case(tmp_path):
    """이어하기로 같은 사례가 다시 기록되면 마지막 레코드를 쓴다."""
    recs = [rec("D01", "성취", error="timeout"), rec("D01", "성취")]
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, recs)])
    targets = judge_targets(load_manifest(path))
    assert [r["case_id"] for _, r in targets] == ["D01"]
    assert targets[0][1]["error"] is None
