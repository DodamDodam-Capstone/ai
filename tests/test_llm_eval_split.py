"""평가셋 dev/holdout 고정 분할 (SCRUM-215)."""

from __future__ import annotations

import pytest

from llm_eval.dataset import DEFAULT_EVAL_SET, load_cases
from llm_eval.split import PINNED_DEV, load_split, make_split, write_split


@pytest.fixture(scope="module")
def cases():
    return load_cases(DEFAULT_EVAL_SET)


def test_split_is_disjoint_and_complete(cases):
    s = make_split(cases, seed=215)
    assert set(s["dev"]).isdisjoint(s["holdout"])
    assert set(s["dev"]) | set(s["holdout"]) == {c.case_id for c in cases}


def test_pinned_cases_stay_in_dev(cases):
    for seed in range(5):
        s = make_split(cases, seed=seed)
        assert {"D66", "D67", "D68"} <= set(s["dev"])


def test_holdout_count_per_category(cases):
    s = make_split(cases, seed=215)
    for cat in {c.category for c in cases}:
        ids = [c.case_id for c in cases if c.category == cat]
        free = [i for i in ids if i not in PINNED_DEV]
        expected = min(len(free), int(len(ids) * 0.3 + 0.5))
        assert sum(i in s["holdout"] for i in ids) == expected


def test_lists_follow_eval_order(cases):
    s = make_split(cases, seed=215)
    order = [c.case_id for c in cases]
    assert s["dev"] == [i for i in order if i in set(s["dev"])]
    assert s["holdout"] == [i for i in order if i in set(s["holdout"])]


def test_same_seed_same_split(cases):
    assert make_split(cases, seed=215) == make_split(cases, seed=215)


def test_write_and_load_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    written = write_split(p, DEFAULT_EVAL_SET, seed=215)
    loaded = load_split(p, DEFAULT_EVAL_SET)
    assert loaded == written
    assert loaded["seed"] == 215
    assert loaded["pinned_dev"] == list(PINNED_DEV)


def test_load_split_rejects_other_eval_set(tmp_path):
    p = tmp_path / "s.json"
    write_split(p, DEFAULT_EVAL_SET, seed=215)
    other = tmp_path / "other.md"
    other.write_text(DEFAULT_EVAL_SET.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_split(p, other)
