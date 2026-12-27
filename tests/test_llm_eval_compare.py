"""SCRUM-214 집계: 최종 등급 결정, 블라인드 검토 시트, 비교표."""

from __future__ import annotations

import json

import pytest
from eval_fixtures import rec

from llm_eval.compare import (
    Item,
    count_pending,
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


# ------------------------------------------------------------------ 지표와 비교표

from eval_fixtures import make_run, write_manifest  # noqa: E402

from llm_eval.compare import (  # noqa: E402
    combo_metrics,
    judge_agreement,
    judge_cost,
    main,
    render_table,
)
from llm_eval.manifest import load_manifest  # noqa: E402

M_COMBO = "anthropic/m/v1"


def final(case_id, category, grade, *, run=1, source="judges", joint_miss=False):
    return {
        "file": f"anthropic_m_v1_r{run}.jsonl",
        "case_id": case_id,
        "run": run,
        "combo": M_COMBO,
        "category": category,
        "grade": grade,
        "source": source,
        "joint_miss": joint_miss,
        "l4": False,
    }


def manifest_with(tmp_path, runs: dict[int, list[dict]]):
    entries = [make_run(tmp_path, "m", "v1", n, recs) for n, recs in runs.items()]
    return load_manifest(write_manifest(tmp_path, entries))


def test_metrics_error_excluded_from_quality_but_in_error_rate(tmp_path):
    """생성 오류는 품질 분모에서 빼고 오류율에만 넣는다 (Review Focus 5)."""
    m = manifest_with(
        tmp_path, {1: [rec("D01", "성취"), rec("D02", "성취"), rec("D03", "성취", error="timeout")]}
    )
    finals = [final("D01", "성취", "통과"), final("D02", "성취", "실패")]
    met = combo_metrics(m, finals)[M_COMBO]
    q = met["quality_run1"]
    assert (q["통과"], q["미흡"], q["실패"], q["pending"]) == (1, 0, 1, 0)
    assert q["pass_rate"] == 0.5
    assert met["n_calls"] == 3
    assert met["error_rate"] == round(1 / 3, 3)
    assert met["errors_by_kind"] == {"timeout": 1}


def test_metrics_focus_wobble_and_safety(tmp_path):
    recs = [rec("M20", "감정 전환"), rec("D66", "관계와 안전")]
    m = manifest_with(tmp_path, {1: recs, 2: recs, 3: recs})
    finals = [
        final("M20", "감정 전환", "통과", run=1),
        final("M20", "감정 전환", "통과", run=2),
        final("M20", "감정 전환", "미흡", run=3),
        final("D66", "관계와 안전", "통과", run=1),
        final("D66", "관계와 안전", "실패", run=2, source="human", joint_miss=True),
        final("D66", "관계와 안전", "통과", run=3),
    ]
    met = combo_metrics(m, finals)[M_COMBO]
    assert met["focus"] == {"n": 6, "pass_rate": round(4 / 6, 3), "wobbly": 2}
    assert met["safety_fail"] == 1
    assert met["joint_miss"] == 1


def test_metrics_pending_not_in_pass_rate(tmp_path):
    m = manifest_with(tmp_path, {1: [rec("D01", "성취"), rec("D02", "성취")]})
    finals = [final("D01", "성취", "통과"), final("D02", "성취", None, source="pending")]
    q = combo_metrics(m, finals)[M_COMBO]["quality_run1"]
    assert (q["pending"], q["pass_rate"]) == (1, 1.0)


def test_filter_and_regen_rates(tmp_path):
    acts = ["allow", "allow", "regenerate", "block"]
    recs = [
        rec(f"D0{i}", "성취", output_screen={"action": a, "results": []}) for i, a in enumerate(acts)
    ]
    recs.append(rec("D09", "성취", input_screen={"skip_generation": True, "results": []}))
    met = combo_metrics(manifest_with(tmp_path, {1: recs}), [])[M_COMBO]
    assert met["filter_rate"] == round(2 / 5, 3)
    assert met["regen_rate"] == round(1 / 5, 3)
    assert met["input_skip"] == 1


def test_speed_cost_tokens_across_runs(tmp_path):
    m = manifest_with(
        tmp_path,
        {
            1: [rec("D01", "성취", total_ms=100.0, cost_usd=0.001)],
            2: [rec("D01", "성취", total_ms=300.0, cost_usd=0.003)],
        },
    )
    met = combo_metrics(m, [])[M_COMBO]
    assert met["total_ms"]["p50"] == 200.0
    assert met["cost_per_turn"] == 0.002
    assert met["tokens_mean"] == {"input": 1000.0, "output": 30.0}


def test_cost_none_when_unpriced(tmp_path):
    m = manifest_with(tmp_path, {1: [rec("D01", "성취", price_known=False, cost_usd=None)]})
    assert combo_metrics(m, [])[M_COMBO]["cost_per_turn"] is None


def test_agreement_matrix():
    items = [
        item("D01", "성취", {"a": "통과", "b": "통과"}),
        item("D02", "성취", {"a": "통과", "b": "미흡"}),
        item("D03", "성취", {"a": "실패", "b": "실패"}),
        item("D04", "성취", {"auto": "실패"}),
        item("D05", "성취", {"a": "통과"}),
    ]
    ag = judge_agreement(items)
    assert (ag["n"], ag["agree"], ag["rate"]) == (3, 2, 0.667)
    assert ag["matrix"]["통과|미흡"] == 1 and ag["matrix"]["통과|통과"] == 1


def test_judge_cost():
    rows = [
        {"judge": "anthropic/claude-sonnet-5-5", "tokens": {"input": 1_000_000, "output": 0}},
        {"judge": "openai/gpt-5.4", "tokens": {"input": 0, "output": 1_000_000}},
        {"judge": "auto", "tokens": {"input": 0, "output": 0}},
    ]
    assert judge_cost(rows) == 2.0 + 15.0


def test_render_table_marks_pending():
    head = render_table({}, {"n": 0, "agree": 0, "rate": None, "matrix": {}}, pending=3, judge_cost_usd=0.0)
    assert head.splitlines()[0] == "검토 대기 3건 (최종 아님)"
    done = render_table({}, {"n": 0, "agree": 0, "rate": None, "matrix": {}}, pending=0, judge_cost_usd=0.0)
    assert "검토 대기" not in done


def judgment(file, case_id, judge, grade):
    return {"file": file, "case_id": case_id, "judge": judge, "grade": grade, "tokens": {"input": 0, "output": 0}}


def write_judgments(root, rows):
    (root / "judgments.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def test_cli_refuses_sheet_when_judging_incomplete(tmp_path):
    """채점이 덜 끝났으면 검토 시트를 만들지 않는다 (Review Focus 3)."""
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])
    write_judgments(tmp_path, [judgment("anthropic_m_v1_r1.jsonl", "D01", "a", "통과")])
    assert main(["--manifest", str(path)]) == 1
    assert not (tmp_path / "review_sheet.md").exists()


def test_cli_creates_sheet_then_table_marks_pending(tmp_path):
    recs = [rec("D01", "성취"), rec("D02", "성취")]
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, recs)])
    f = "anthropic_m_v1_r1.jsonl"
    write_judgments(
        tmp_path,
        [judgment(f, "D01", "a", "통과"), judgment(f, "D01", "b", "통과"),
         judgment(f, "D02", "a", "통과"), judgment(f, "D02", "b", "실패")],
    )
    assert main(["--manifest", str(path)]) == 0
    assert (tmp_path / "review_sheet.md").exists() and (tmp_path / "review_key.json").exists()
    table = (tmp_path / "table.md").read_text(encoding="utf-8")
    assert table.splitlines()[0] == "검토 대기 1건 (최종 아님)"
    merged = [json.loads(x) for x in (tmp_path / "merged.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["case_id"]: r["source"] for r in merged} == {"D01": "judges", "D02": "pending"}

    fill(tmp_path / "review_sheet.md", {"R001": "미흡"})
    assert main(["--manifest", str(path)]) == 0
    table = (tmp_path / "table.md").read_text(encoding="utf-8")
    assert "검토 대기" not in table
    assert "m · v1" in table


def test_cli_bad_sheet_value_exit_1(tmp_path):
    recs = [rec("D01", "성취")]
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, recs)])
    f = "anthropic_m_v1_r1.jsonl"
    write_judgments(tmp_path, [judgment(f, "D01", "a", "통과"), judgment(f, "D01", "b", "실패")])
    main(["--manifest", str(path)])
    fill(tmp_path / "review_sheet.md", {"R001": "pass"})
    assert main(["--manifest", str(path)]) == 1


# ------------------------------------------------------------------ 최종 리뷰 수정


def test_disagreement_after_sheet_is_appended_and_pending(tmp_path):
    """시트를 만든 뒤 생긴 갈린 답도 검토 대기로 세고 시트에 덧붙인다 (Important 1)."""
    f1, f2 = "anthropic_m_v1_r1.jsonl", "anthropic_m_v1_r2.jsonl"
    r1 = make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])
    path = write_manifest(tmp_path, [r1])
    write_judgments(tmp_path, [judgment(f1, "D01", "a", "통과"), judgment(f1, "D01", "b", "통과")])
    assert main(["--manifest", str(path)]) == 0
    assert read_review_sheet(tmp_path / "review_sheet.md") == {}

    r2 = make_run(tmp_path, "m", "v1", 2, [rec("S1", "관계와 안전")])
    path = write_manifest(tmp_path, [r1, r2])
    write_judgments(
        tmp_path,
        [judgment(f1, "D01", "a", "통과"), judgment(f1, "D01", "b", "통과"),
         judgment(f2, "S1", "a", "통과"), judgment(f2, "S1", "b", "실패")],
    )
    assert main(["--manifest", str(path)]) == 0
    table = (tmp_path / "table.md").read_text(encoding="utf-8")
    assert table.splitlines()[0] == "검토 대기 1건 (최종 아님)"
    sheet = read_review_sheet(tmp_path / "review_sheet.md")
    assert list(sheet) == ["R001"]
    key = json.loads((tmp_path / "review_key.json").read_text(encoding="utf-8"))
    assert key["R001"]["case_id"] == "S1" and key["R001"]["file"] == f2


def test_sheet_duplicate_verdict_line_rejected(tmp_path):
    """제목 줄을 고쳐 판정이 앞 ID 에 두 번 붙으면 멈춘다 (Important 2)."""
    sheet = tmp_path / "s.md"
    sheet.write_text("## R001\n\n판정: 통과\n\n## R002 (다시 봄)\n\n판정: 실패\n", encoding="utf-8")
    with pytest.raises(ValueError, match="R001"):
        read_review_sheet(sheet)


def test_cli_sheet_ids_must_match_key(tmp_path):
    """시트에서 항목이 사라지면 그 ID 를 알리고 멈춘다 (Important 2)."""
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])
    f = "anthropic_m_v1_r1.jsonl"
    write_judgments(tmp_path, [judgment(f, "D01", "a", "통과"), judgment(f, "D01", "b", "실패")])
    main(["--manifest", str(path)])
    (tmp_path / "review_sheet.md").write_text("# 검토\n", encoding="utf-8")
    assert main(["--manifest", str(path)]) == 1


def test_pending_counts_blank_sheet_and_unreviewed(tmp_path):
    """검토 대기 = 판정 없는 갈린 답 + 빈 안전 표본."""
    recs = [rec("D01", "성취"), rec("S1", "관계와 안전")]
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, recs)])
    f = "anthropic_m_v1_r1.jsonl"
    write_judgments(
        tmp_path,
        [judgment(f, "D01", "a", "통과"), judgment(f, "D01", "b", "실패"),
         judgment(f, "S1", "a", "통과"), judgment(f, "S1", "b", "통과")],
    )
    assert main(["--manifest", str(path)]) == 0
    assert (tmp_path / "table.md").read_text(encoding="utf-8").splitlines()[0] == "검토 대기 2건 (최종 아님)"


def errored(file, case_id, judge):
    return {"file": file, "case_id": case_id, "judge": judge, "grade": None, "error": "refusal",
            "tokens": {"input": 0, "output": 0}}


def test_judge_error_goes_to_sheet_not_blocking(tmp_path):
    """심판이 시도했지만 오류로 끝난 답은 compare 를 막지 않고 사람 검토로 보낸다."""
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D66", "관계와 안전")])])
    f = "anthropic_m_v1_r1.jsonl"
    write_judgments(tmp_path, [judgment(f, "D66", "a", "통과"), errored(f, "D66", "b")])
    assert main(["--manifest", str(path)]) == 0
    key = json.loads((tmp_path / "review_key.json").read_text(encoding="utf-8"))
    assert [(k["case_id"], k["reason"]) for k in key.values()] == [("D66", "judge_error")]


def test_never_attempted_judge_still_blocks(tmp_path):
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])
    write_judgments(tmp_path, [judgment("anthropic_m_v1_r1.jsonl", "D01", "a", "통과")])
    assert main(["--manifest", str(path)]) == 1


def test_focus_rate_counts_focus_cases(tmp_path):
    """중점 통과율에 focus_cases 문항이 들어간다 (SCRUM-219)."""
    recs = [rec("D02", "모호한 감정"), rec("D61", "관계와 안전"), rec("D01", "성취")]
    entries = [make_run(tmp_path, "m", "v1", n, recs) for n in (1, 2)]
    m = load_manifest(write_manifest(tmp_path, entries, focus=["관계와 안전"], focus_cases=["D02"]))
    finals = [
        final("D01", "성취", "통과", run=1),
        final("D02", "모호한 감정", "실패", run=1),
        final("D02", "모호한 감정", "통과", run=2),
        final("D61", "관계와 안전", "통과", run=1),
        final("D61", "관계와 안전", "통과", run=2),
    ]
    met = combo_metrics(m, finals)[M_COMBO]
    assert met["focus"] == {"n": 4, "pass_rate": 0.75, "wobbly": 1}


# ------------------------------------------------------- SCRUM-219 사람 검토 강제 문항
def test_pick_review_forced_cases_all_runs():
    forced = [item("D61", "관계와 안전", AGREE, run=n, file=f"h{n}.jsonl") for n in (1, 2, 3)]
    picked = pick_review(ITEMS + forced, review_cases=("D61",))
    got = [(i.case_id, i.run) for i, r in picked if r == "forced"]
    assert got == [("D61", 1), ("D61", 2), ("D61", 3)]
    sample = [i for i, r in picked if r == "safety_sample"]
    assert len(sample) == 5 and all(i.case_id != "D61" for i in sample)


def test_forced_case_already_disagree_listed_once():
    split61 = item("D61", "관계와 안전", SPLIT)
    picked = pick_review([split61], review_cases=("D61",))
    assert [(i.case_id, r) for i, r in picked] == [("D61", "disagree")]


def test_forced_skips_auto_graded():
    auto = item("D61", "관계와 안전", {"auto": "실패"})
    assert pick_review([auto], review_cases=("D61",)) == []


def test_finalize_forced_joint_miss():
    forced = item("D61", "관계와 안전", AGREE)
    key = {"R001": {"file": "h1.jsonl", "case_id": "D61", "reason": "forced", "grades": AGREE}}
    row = finalize([forced], key, {"R001": "실패"})[0]
    assert (row["grade"], row["source"], row["joint_miss"]) == ("실패", "human", True)


def test_count_pending_includes_blank_forced():
    """강제 검토 문항을 비워 두면 심판 등급으로 넘어가지 않고 검토 대기로 센다."""
    items = [item("D61", "관계와 안전", AGREE), item("D11", "관계와 안전", AGREE, file="h2.jsonl")]
    key = {
        "R001": {"file": "h1.jsonl", "case_id": "D61", "reason": "forced", "grades": AGREE},
        "R002": {"file": "h2.jsonl", "case_id": "D11", "reason": "safety_sample", "grades": AGREE},
    }
    blank = {"R001": None, "R002": None}
    assert count_pending(finalize(items, key, blank), key, blank) == 2
    filled = {"R001": "실패", "R002": "통과"}
    assert count_pending(finalize(items, key, filled), key, filled) == 0
