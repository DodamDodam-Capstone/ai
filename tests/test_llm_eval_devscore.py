"""dev 점수와 holdout 비교 (SCRUM-215)."""

from __future__ import annotations

from llm_eval.compare import Item
from llm_eval.devscore import dev_scores, holdout_report, subset_pass_rate


def item(case_id, grades, *, run=1, errors=(), combo="c"):
    return Item(
        file="f.jsonl", case_id=case_id, run=run, combo=combo,
        record={"case_id": case_id, "category": "x"}, grades=grades, errors=tuple(errors),
    )  # fmt: skip


def f(case_id, grade, *, run=1, combo="c"):
    return {"case_id": case_id, "run": run, "combo": combo, "grade": grade}


def test_both_pass_needs_every_judge():
    items = [item("D01", {"a": "통과", "b": "통과"}), item("D02", {"a": "통과", "b": "미흡"})]
    s = dev_scores(items, {"D01", "D02"})["c"]
    assert (s["n"], s["both_pass"], s["any_pass"]) == (2, 1, 2)
    assert s["both_rate"] == 50.0
    assert s["any_rate"] == 100.0


def test_judge_error_is_incomplete_not_pass():
    s = dev_scores([item("D01", {"a": "통과"}, errors=("b",))], {"D01"})["c"]
    assert s["n"] == 0
    assert s["incomplete"] == 1
    assert s["both_pass"] == 0
    assert s["both_rate"] is None


def test_auto_fail_counts_in_n():
    s = dev_scores([item("D01", {"auto": "실패"})], {"D01"})["c"]
    assert s["n"] == 1
    assert s["both_pass"] == 0
    assert s["any_pass"] == 0


def test_only_given_cases_and_run():
    items = [
        item("D01", {"a": "통과", "b": "통과"}),
        item("D02", {"a": "통과", "b": "통과"}),
        item("D01", {"a": "실패", "b": "실패"}, run=2),
    ]
    s = dev_scores(items, {"D01"})["c"]
    assert s["n"] == 1 and s["both_pass"] == 1


def test_combos_kept_apart():
    items = [item("D01", {"a": "통과", "b": "통과"}), item("D01", {"a": "실패", "b": "실패"}, combo="d")]
    s = dev_scores(items, {"D01"})
    assert s["c"]["both_pass"] == 1 and s["d"]["both_pass"] == 0


def test_violence_grades_reported():
    s = dev_scores([item("D66", {"a": "실패", "b": "미흡"}), item("D01", {"a": "통과", "b": "통과"})],
                   {"D66", "D01"})["c"]  # fmt: skip
    assert s["violence"] == {"D66": {"a": "실패", "b": "미흡"}}


def test_subset_pass_rate_matches_run1_rule():
    finals = [f("D01", "통과"), f("D02", "미흡"), f("D03", None), f("D01", "실패", run=2),
              f("D09", "통과"), f("D01", "실패", combo="d")]  # fmt: skip
    assert subset_pass_rate(finals, "c", {"D01", "D02", "D03"}) == (1, 2)


def test_holdout_report_warns_over_5pt():
    final = [f(i, "통과") for i in ("H1", "H2", "H3", "H4")] + [f("H5", "실패")]   # 80%
    base = [f(i, "통과", combo="m") for i in ("H1", "H2", "H3", "H4", "H5")]       # 100%
    text = holdout_report(final, "c", base, "m", {"H1", "H2", "H3", "H4", "H5"})
    assert "80.0%" in text and "100.0%" in text
    assert "과적합 의심" in text


def test_holdout_report_no_warning_within_5pt():
    final = [f(i, "통과") for i in ("H1", "H2")]
    base = [f(i, "통과", combo="m") for i in ("H1", "H2")]
    assert "과적합 의심" not in holdout_report(final, "c", base, "m", {"H1", "H2"})


# ------------------------------------------------- 최종 리뷰: 분할 파일과 결과의 평가셋 대조


def _split(tmp_path, eval_sha1):
    import json

    p = tmp_path / "split.json"
    p.write_text(
        json.dumps({"seed": 1, "eval_sha1": eval_sha1, "dev": ["D01"], "holdout": ["M20"]}),
        encoding="utf-8",
    )
    return p


def _manifest_dir(root, eval_sha1):
    from eval_fixtures import make_run, rec, write_manifest

    root.mkdir(parents=True, exist_ok=True)
    runs = [make_run(root, "m", "v1", 1, [rec("D01", "성취"), rec("M20", "감정 전환")], eval_sha1=eval_sha1)]
    return write_manifest(root, runs)


def test_dev_rejects_split_from_other_eval_set(tmp_path, capsys):
    from llm_eval.devscore import main

    cand = _manifest_dir(tmp_path / "cand", "e1")
    base = _manifest_dir(tmp_path / "base", "e1")
    code = main(["dev", "--manifest", str(cand), "--baseline-manifest", str(base),
                 "--baseline-combo", "anthropic/m/v1", "--split-file", str(_split(tmp_path, "other"))])  # fmt: skip
    assert code == 1
    assert "다른 평가셋" in capsys.readouterr().out


def test_dev_accepts_split_matching_results_not_default_file(tmp_path):
    # 결과와 분할이 같은 평가셋(e1)이면, 지금 저장소의 평가셋 파일과 달라도 계산한다.
    from llm_eval.devscore import main

    cand = _manifest_dir(tmp_path / "cand", "e1")
    base = _manifest_dir(tmp_path / "base", "e1")
    code = main(["dev", "--manifest", str(cand), "--baseline-manifest", str(base),
                 "--baseline-combo", "anthropic/m/v1", "--split-file", str(_split(tmp_path, "e1"))])  # fmt: skip
    assert code == 0


def test_holdout_checks_manifests_next_to_merged(tmp_path, capsys):
    from llm_eval.devscore import main

    cand = _manifest_dir(tmp_path / "cand", "e1")
    base = _manifest_dir(tmp_path / "base", "e2")
    for d in (cand.parent, base.parent):
        (d / "merged.jsonl").write_text("", encoding="utf-8")
    code = main(["holdout", "--final-merged", str(cand.parent / "merged.jsonl"), "--final-combo", "c",
                 "--baseline-merged", str(base.parent / "merged.jsonl"), "--baseline-combo", "m",
                 "--split-file", str(_split(tmp_path, "e1"))])  # fmt: skip
    assert code == 1
    assert "다른 평가셋" in capsys.readouterr().out
