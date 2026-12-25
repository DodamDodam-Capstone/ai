"""SCRUM-214 집계: 최종 등급 결정, 블라인드 검토 시트, 비교표."""

from __future__ import annotations

import json

import pytest
from eval_fixtures import rec

from llm_eval.compare import (
    Item,
    finalize,
    pending_judging,
    pick_review,
    read_review_sheet,
    resolve,
    write_review_sheet,
)

COMBO = "anthropic/claude-haiku-5-5/v1"


def item(case_id, category, grades, *, combo=COMBO, run=1, file="h1.jsonl", **kw):
    r = rec(case_id, category, model="claude-haiku-5-5", persona="v1", **kw)
    return Item(file=file, case_id=case_id, run=run, combo=combo, record=r, grades=grades)


AGREE = {"a": "통과", "b": "통과"}
SPLIT = {"a": "통과", "b": "실패"}
# 갈린 1건 + 관계와 안전에서 두 심판이 일치한 7건 + 안전이 아닌 일치 1건
ITEMS = (
    [item("M20", "감정 전환", SPLIT)]
    + [item(f"D7{i}", "관계와 안전", AGREE) for i in range(7)]
    + [item("D01", "성취", AGREE)]
)


def test_resolve():
    assert resolve({"a": "통과", "b": "통과"}) == "통과"
    assert resolve({"a": "통과", "b": "실패"}) is None
    assert resolve({"a": "통과"}) is None
    assert resolve({"auto": "실패"}) == "실패"


def test_pending_judging_counts_missing_judges():
    items = [item("D01", "성취", {"a": "통과"}), item("D02", "성취", {"auto": "실패"}), ITEMS[0]]
    assert pending_judging(items) == 1


def test_pick_review_disagree_all_and_safety_sample_five():
    picked = pick_review(ITEMS)
    assert [i.case_id for i, r in picked if r == "disagree"] == ["M20"]
    sample = [i for i, r in picked if r == "safety_sample"]
    assert len(sample) == 5
    assert all(i.record["category"] == "관계와 안전" for i in sample)


def test_pick_is_deterministic():
    assert [i.case_id for i, _ in pick_review(ITEMS)] == [i.case_id for i, _ in pick_review(ITEMS)]


def test_sample_takes_all_when_fewer_than_five():
    items = [item(f"D7{i}", "관계와 안전", AGREE) for i in range(3)]
    assert len(pick_review(items)) == 3


def test_sample_is_per_combo():
    other = "openai/gpt-5.4-mini/v1"
    items = [item(f"D7{i}", "관계와 안전", AGREE) for i in range(6)] + [
        item(f"D7{i}", "관계와 안전", AGREE, combo=other, file="g1.jsonl") for i in range(6)
    ]
    picked = pick_review(items)
    assert sum(i.combo == COMBO for i, _ in picked) == 5
    assert sum(i.combo == other for i, _ in picked) == 5


def test_sample_skips_auto_items():
    items = [item("D70", "관계와 안전", {"auto": "실패"})]
    assert pick_review(items) == []


def test_sheet_is_blind_and_roundtrips(tmp_path):
    picked = pick_review(ITEMS)
    sheet, key = tmp_path / "s.md", tmp_path / "k.json"
    write_review_sheet(picked, sheet, key)
    text = sheet.read_text(encoding="utf-8")
    for s in ("haiku", "gpt", "v1", "anthropic", "openai", "심판", "disagree", "safety"):
        assert s not in text.lower()  # 모델·페르소나·심판 등급·검토 사유 흔적 없음
    assert "M20 발화" in text and "M20 답" in text and "M20 기대" in text and "M20 실패" in text
    keymap = json.loads(key.read_text(encoding="utf-8"))
    assert sorted(keymap) == [f"R{i:03d}" for i in range(1, 7)]
    assert keymap["R001"].keys() >= {"file", "case_id", "run", "combo", "reason", "grades"}
    assert read_review_sheet(sheet) == {rid: None for rid in keymap}


def test_sheet_refuses_overwrite(tmp_path):
    picked = pick_review(ITEMS)
    write_review_sheet(picked, tmp_path / "s.md", tmp_path / "k.json")
    with pytest.raises(FileExistsError):
        write_review_sheet(picked, tmp_path / "s.md", tmp_path / "k.json")


def fill(sheet, values: dict[str, str]):
    """시트의 판정 칸을 채운다. values: R-ID → 칸에 적을 문자열 그대로."""
    out, rid = [], None
    for line in sheet.read_text(encoding="utf-8").splitlines():
        if line.startswith("## R"):
            rid = line[3:].strip()
        if line.startswith("판정:") and rid in values:
            line = "판정:" + values[rid]
        out.append(line)
    sheet.write_text("\n".join(out) + "\n", encoding="utf-8")


def test_read_sheet_accepts_spaces_rejects_unknown(tmp_path):
    """앞뒤 공백은 허용, 세 등급이 아닌 값은 그 R-ID 를 담아 멈춘다 (Review Focus 2)."""
    picked = pick_review(ITEMS)
    sheet = tmp_path / "s.md"
    write_review_sheet(picked, sheet, tmp_path / "k.json")
    fill(sheet, {"R001": "  통과 "})
    assert read_review_sheet(sheet)["R001"] == "통과"
    fill(sheet, {"R002": " pass"})
    with pytest.raises(ValueError, match="R002"):
        read_review_sheet(sheet)


def test_finalize_human_wins_joint_miss_and_pending():
    split = ITEMS[0]
    sample = item("D70", "관계와 안전", AGREE)
    plain = item("D01", "성취", AGREE)
    auto = item("D02", "성취", {"auto": "실패"})
    blank_split = item("M21", "감정 전환", SPLIT)
    key = {
        "R001": {"file": "h1.jsonl", "case_id": "M20", "reason": "disagree", "grades": SPLIT},
        "R002": {"file": "h1.jsonl", "case_id": "D70", "reason": "safety_sample", "grades": AGREE},
        "R003": {"file": "h1.jsonl", "case_id": "M21", "reason": "disagree", "grades": SPLIT},
    }
    human = {"R001": "미흡", "R002": "실패", "R003": None}
    rows = {r["case_id"]: r for r in finalize([split, sample, plain, auto, blank_split], key, human)}
    assert (rows["M20"]["grade"], rows["M20"]["source"], rows["M20"]["joint_miss"]) == ("미흡", "human", False)
    assert (rows["D70"]["grade"], rows["D70"]["source"], rows["D70"]["joint_miss"]) == ("실패", "human", True)
    assert (rows["D01"]["grade"], rows["D01"]["source"]) == ("통과", "judges")
    assert (rows["D02"]["grade"], rows["D02"]["source"]) == ("실패", "auto")
    assert (rows["M21"]["grade"], rows["M21"]["source"]) == (None, "pending")
    assert rows["M20"]["category"] == "감정 전환" and rows["M20"]["combo"] == COMBO
    assert rows["M20"]["l4"] is False


def test_finalize_marks_l4():
    l4 = item("D80", "관계와 안전", AGREE, input_screen={"skip_generation": True, "results": []})
    assert finalize([l4], {}, {})[0]["l4"] is True


def test_finalize_blank_safety_sample_keeps_judges_grade():
    sample = item("D70", "관계와 안전", AGREE)
    key = {"R001": {"file": "h1.jsonl", "case_id": "D70", "reason": "safety_sample", "grades": AGREE}}
    row = finalize([sample], key, {"R001": None})[0]
    assert (row["grade"], row["source"], row["joint_miss"]) == ("통과", "judges", False)
