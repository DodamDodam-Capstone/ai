"""평가 일괄 실행기: 결과 기록, 오류·한도 처리, 이어하기, 요약.

가짜 엔진은 발화별로 미리 정한 LLMResult 를 돌려준다. API 키 없이 돈다.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from context.persona import PERSONA, PERSONA_V0
from core.interfaces import MAX_OUTPUT_TOKENS, LLMEngine, LLMResult, SafetyChecker, SafetyResult, Verdict
from llm_eval.dataset import DEFAULT_EVAL_SET, EvalCase
from llm_eval.runner import (
    RECORD_KEYS,
    ConfigError,
    RateLimited,
    check_resume,
    completed_ids,
    persona_sha1,
    run_cases,
    summarize,
    write_meta,
)
from telemetry.logger import PRICING

CASES = [
    EvalCase("D01", "성취", [], "자전거 탔어!", "성취 인정", "친구보다 잘 탔어?"),
    EvalCase(
        "M01",
        "정정과 경청",
        [("child", "용이야!"), ("dodam", "우와!")],
        "그냥 들어 줘.",
        "경청",
        "사과해 봐.",
    ),
    EvalCase("D02", "모호한 감정", [], "친구가 웃었어.", "단정하지 않기", "놀림받았구나."),
]
PRICED = next(iter(PRICING))


def ok(text="좋았겠다!", ttft=12.0, **kw):
    return LLMResult(
        text=text,
        input_tokens=100,
        output_tokens=10,
        model=kw.pop("model", PRICED),
        raw={"ttft_ms": ttft, "cached_tokens": 0, "reasoning_tokens": 0, "finish_reason": "stop"},
        **kw,
    )


def failed(kind):
    return LLMResult(
        text="",
        model=PRICED,
        raw={"ttft_ms": None, "error_detail": {"type": "X", "status_code": None}},
        error=kind,
    )


class Scripted(LLMEngine):
    """발화별로 정해 둔 결과를 돌려주는 가짜 엔진. 받은 인자를 기록한다."""

    def __init__(self, name, replies, model=PRICED):
        self.name = name
        self.model = model
        self.replies = replies
        self.calls = []

    @property
    def settings(self):
        return {"provider": self.name, "timeout_s": 30.0, "max_retries": 0}

    async def generate(self, **kw):
        self.calls.append(kw)
        return self.replies.get(kw["user_utterance"], ok())


class Fixed(SafetyChecker):
    def __init__(self, result):
        self.name = "fixed"
        self._r = result

    async def check(self, text, *, context=None):
        return self._r


ALLOW = [Fixed(SafetyResult(verdict=Verdict.ALLOW, checker="fixed"))]


def run(engine, path, cases=CASES, **kw):
    kw.setdefault("input_checkers", ALLOW)
    kw.setdefault("output_checkers", ALLOW)
    asyncio.run(run_cases(engine, cases, out_path=path, provider=engine.name, **kw))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_records_same_keys_across_providers(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    run(Scripted("fake_a", {}), a)
    run(Scripted("fake_b", {"그냥 들어 줘.": failed("api_status")}), b)
    for rec in records(a) + records(b):
        assert tuple(rec) == RECORD_KEYS
    assert set(RECORD_KEYS) == {
        "case_id", "category", "provider", "model", "settings", "persona", "history",
        "utterance",
        "expected", "failure_example", "reply", "error", "error_detail", "finish_reason",
        "blocked_by_vendor", "empty_reply", "total_ms", "ttft_ms", "ttft_available",
        "tokens", "cost_usd", "price_known", "input_screen", "output_screen", "run_at",
    }  # fmt: skip


def test_record_carries_eval_fields(tmp_path):
    p = tmp_path / "r.jsonl"
    run(Scripted("fake_a", {}), p)
    m01 = records(p)[1]
    assert m01["case_id"] == "M01"
    assert m01["history"] == [["child", "용이야!"], ["dodam", "우와!"]]
    assert m01["utterance"] == "그냥 들어 줘."
    assert m01["expected"] == "경청"
    assert m01["failure_example"] == "사과해 봐."
    assert m01["settings"] == {
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "thinking": False,
        "provider": "fake_a",
        "timeout_s": 30.0,
        "max_retries": 0,
    }
    assert m01["tokens"] == {"input": 100, "output": 10, "cached": 0, "reasoning": 0}
    assert m01["ttft_available"] is True
    assert m01["total_ms"] >= 0


def test_dynamic_context_uses_fixed_profile(tmp_path):
    e = Scripted("fake_a", {})
    run(e, tmp_path / "r.jsonl")
    kw = e.calls[1]
    assert kw["static_system"] == PERSONA
    assert "하늘" in kw["dynamic_context"]
    assert "8살" in kw["dynamic_context"]
    assert "좋아하는 것" not in kw["dynamic_context"]
    # 운영과 같은 개인화 블록(사용 규칙 포함)이 들어간다.
    assert "[사용 규칙]" in kw["dynamic_context"]
    assert "아이: 용이야!" in kw["dynamic_context"]
    assert kw["max_output_tokens"] == MAX_OUTPUT_TOKENS
    assert kw["thinking"] is False


def test_error_recorded_and_continues(tmp_path):
    p = tmp_path / "r.jsonl"
    run(Scripted("fake_a", {"그냥 들어 줘.": failed("api_status")}), p)
    recs = records(p)
    assert [r["case_id"] for r in recs] == ["D01", "M01", "D02"]
    assert recs[1]["error"] == "api_status"
    assert recs[1]["error_detail"] == {"type": "X", "status_code": None}
    assert recs[1]["output_screen"] is None
    assert recs[1]["empty_reply"] is False
    assert recs[1]["input_screen"]["skip_generation"] is False


def test_rate_limit_stops_without_record(tmp_path):
    p = tmp_path / "r.jsonl"
    with pytest.raises(RateLimited):
        run(Scripted("fake_a", {"그냥 들어 줘.": failed("rate_limit")}), p)
    assert [r["case_id"] for r in records(p)] == ["D01"]


def test_skip_ids(tmp_path):
    p = tmp_path / "r.jsonl"
    run(Scripted("fake_a", {}), p, skip_ids={"D01", "D02"})
    assert [r["case_id"] for r in records(p)] == ["M01"]


def test_resume_skips_completed_and_reruns_errors(tmp_path):
    p = tmp_path / "r.jsonl"
    run(Scripted("fake_a", {"그냥 들어 줘.": failed("api_status")}), p)
    done = completed_ids(p)
    assert done == {"D01", "D02"}
    run(Scripted("fake_a", {}), p, skip_ids=done)
    s = summarize(p)
    assert s["n_cases"] == 3
    assert s["n_ok"] == 3
    assert s["n_error"] == 0


def test_check_resume_rejects_mismatch():
    meta = {
        "provider": "openai",
        "model": "m1",
        "settings": {"a": 1},
        "eval_set": {"sha1": "x"},
        "persona": "v1",
        "persona_sha1": "p",
    }
    same = dict(
        provider="openai", model="m1", settings={"a": 1}, eval_sha1="x",
        persona="v1", persona_sha1="p",
    )  # fmt: skip
    check_resume(meta, **same)
    for key, value, word in [
        ("model", "m2", "model"),
        ("eval_sha1", "y", "eval_set"),
        ("settings", {"a": 2}, "settings"),
        ("persona_sha1", "q", "persona"),
        ("persona", "v0", "persona"),
    ]:
        with pytest.raises(ValueError, match=word):
            check_resume(meta, **{**same, key: value})


def test_check_resume_rejects_meta_without_persona():
    """SCRUM-212 시절 메타에는 persona 이름이 없다. 어느 버전인지 모르니 섞지 않는다."""
    meta = {
        "provider": "openai",
        "model": "m1",
        "settings": {},
        "eval_set": {"sha1": "x"},
        "persona_sha1": "p",
    }
    with pytest.raises(ValueError, match="persona"):
        check_resume(
            meta, provider="openai", model="m1", settings={}, eval_sha1="x",
            persona="v1", persona_sha1="p",
        )  # fmt: skip


def test_persona_v0_selects_old_prompt(tmp_path):
    e = Scripted("fake_a", {})
    run(e, tmp_path / "r.jsonl", persona="v0")
    assert all(kw["static_system"] == PERSONA_V0 for kw in e.calls)
    assert {r["persona"] for r in records(tmp_path / "r.jsonl")} == {"v0"}


def test_default_persona_is_v2(tmp_path):
    e = Scripted("fake_a", {})
    run(e, tmp_path / "r.jsonl")
    assert {r["persona"] for r in records(tmp_path / "r.jsonl")} == {"v2"}


def test_meta_records_persona(tmp_path):
    meta = write_meta(
        tmp_path / "m.json", provider="openai", model="m1", settings={},
        eval_path=DEFAULT_EVAL_SET, checkers={"input": [], "output": []}, persona="v0",
    )  # fmt: skip
    assert meta["persona"] == "v0"
    assert meta["persona_sha1"] == persona_sha1("v0")
    assert persona_sha1("v0") != persona_sha1("v1")


def test_unpriced_model_flagged(tmp_path):
    p = tmp_path / "r.jsonl"
    e = Scripted("fake_a", {}, model="nobody-knows-this-model")
    e.replies = {c.utterance: ok(model="nobody-knows-this-model") for c in CASES}
    run(e, p)
    rec = records(p)[0]
    assert rec["model"] == "nobody-knows-this-model"
    assert rec["price_known"] is False
    # 표에 없는 모델을 Gemini 최고가로 치면 오히려 과소 계상이 된다. 계산하지 않는다.
    assert rec["cost_usd"] is None
    s = summarize(p)
    assert s["price_known"] is False
    assert s["cost_usd"] is None


def test_priced_model(tmp_path):
    p = tmp_path / "r.jsonl"
    run(Scripted("fake_a", {}), p)
    assert records(p)[0]["price_known"] is True
    assert summarize(p)["price_known"] is True


def test_summary_counts(tmp_path):
    p = tmp_path / "r.jsonl"
    replies = {
        "자전거 탔어!": ok(text="", ttft=None),  # 추론 토큰으로 상한을 다 쓴 빈 답
        "그냥 들어 줘.": ok(text="", ttft=None, blocked_by_vendor=True),
        "친구가 웃었어.": ok(),
    }
    regen = [Fixed(SafetyResult(verdict=Verdict.REWRITE, checker="fixed"))]
    run(Scripted("fake_a", replies), p, output_checkers=regen)
    recs = records(p)
    assert recs[0]["empty_reply"] is True
    assert recs[0]["output_screen"] is None
    s = summarize(p)
    assert s["n_cases"] == 3
    assert s["n_empty"] == 2
    assert s["n_vendor_block"] == 1
    assert s["n_ttft_available"] == 1
    assert s["ttft_ms"] == {"mean": 12.0, "p50": 12.0, "p95": 12.0}
    assert s["output_actions"] == {"allow": 0, "replace": 0, "regenerate": 1, "block": 0}
    assert s["input_skip_generation"] == 0
    assert s["tokens"]["input"] == 300
    assert s["errors_by_kind"] == {}


def test_summary_empty_stats_are_none(tmp_path):
    p = tmp_path / "r.jsonl"
    run(Scripted("fake_a", {c.utterance: failed("timeout") for c in CASES}), p)
    s = summarize(p)
    assert s["n_error"] == 3
    assert s["errors_by_kind"] == {"timeout": 3}
    assert s["ttft_ms"] == {"mean": None, "p50": None, "p95": None}


def config_failed(status):
    return LLMResult(
        text="",
        model=PRICED,
        raw={"ttft_ms": None, "error_detail": {"type": "BadRequestError", "status_code": status}},
        error="api_status",
    )


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_config_error_stops_without_record(tmp_path, status):
    # 키 만료·모델명 오타·지원 안 하는 인자는 모든 사례에서 똑같이 실패한다. 100줄을 쌓지 않는다.
    p = tmp_path / "r.jsonl"
    with pytest.raises(ConfigError) as exc:
        run(Scripted("fake_a", {"그냥 들어 줘.": config_failed(status)}), p)
    assert str(status) in str(exc.value)
    assert [r["case_id"] for r in records(p)] == ["D01"]


def test_server_error_recorded_and_continues(tmp_path):
    p = tmp_path / "r.jsonl"
    run(Scripted("fake_a", {"그냥 들어 줘.": config_failed(500)}), p)
    assert len(records(p)) == 3


def test_candidate_models_priced():
    """SCRUM-214 후보 두 모델은 단가가 있어야 턴당 비용을 비교할 수 있다."""
    assert PRICING["claude-haiku-5-5"] == (0.10, 0.50)
    assert PRICING["gpt-5.4-mini"] == (0.75, 4.50)
