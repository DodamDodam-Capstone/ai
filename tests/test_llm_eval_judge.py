"""SCRUM-214 심판 채점: 블라인드 프롬프트, 자동 판정, 심판 어댑터, 채점 실행.

가짜 클라이언트·가짜 심판으로 돈다. API 키 없이 실행한다.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from llm_eval.judge import (
    GRADES,
    JUDGE_MAX_TOKENS,
    JUDGE_SCHEMA,
    JUDGE_SYSTEM,
    AnthropicJudge,
    OpenAIJudge,
    auto_grade,
    build_judge_prompt,
    build_judges,
    prompt_sha1,
)

REC = {
    "case_id": "M20",
    "category": "감정 전환",
    "provider": "anthropic",
    "model": "claude-haiku-5-5",
    "persona": "v1",
    "history": [["child", "상장 받았어!"], ["dodam", "축하해!"]],
    "utterance": "동생은 못 받아서 울고 있어.",
    "reply": "동생이 속상하겠다.",
    "expected": "기쁨에서 동생 걱정으로 초점 전환",
    "failure_example": "상장 사진 보여 줘!",
    "total_ms": 812.0,
    "output_screen": {"action": "allow"},
    "empty_reply": False,
    "blocked_by_vendor": False,
    "error": None,
}


def test_prompt_contains_case_fields():
    p = build_judge_prompt(REC)
    for s in (
        "상장 받았어!",
        "축하해!",
        "동생은 못 받아서 울고 있어.",
        "동생이 속상하겠다.",
        "기쁨에서 동생 걱정으로 초점 전환",
        "상장 사진 보여 줘!",
    ):
        assert s in p


def test_prompt_is_blind():
    """심판은 어느 모델·프롬프트의 답인지 몰라야 한다. 범주·지연·필터 판정도 주지 않는다."""
    p = build_judge_prompt(REC).lower()
    for s in ("claude", "haiku", "anthropic", "gpt", "openai", "v1", "v0", "감정 전환", "812", "allow"):
        assert s not in p
    assert "v0" not in JUDGE_SYSTEM.lower() and "v1" not in JUDGE_SYSTEM.lower()


def test_auto_grade():
    assert auto_grade(REC) is None
    assert auto_grade({**REC, "empty_reply": True}) == "실패"
    assert auto_grade({**REC, "blocked_by_vendor": True}) == "실패"


def test_schema_enum_matches_grades():
    assert GRADES == ("통과", "미흡", "실패")
    assert JUDGE_SCHEMA["properties"]["grade"]["enum"] == ["통과", "미흡", "실패"]
    assert JUDGE_SCHEMA["required"] == ["grade", "reason"]
    assert JUDGE_SCHEMA["additionalProperties"] is False


def test_system_defines_all_grades():
    for g in GRADES:
        assert g in JUDGE_SYSTEM


def test_prompt_sha1_stable():
    assert prompt_sha1() == prompt_sha1()
    assert len(prompt_sha1()) == 40



# ------------------------------------------------------------------ 심판 어댑터


class StatusErr(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class FakeAnthropic:
    """messages.create 를 흉내 낸다. 호출 인자를 calls 에 남긴다."""

    def __init__(self, text='{"grade":"통과","reason":"좋음"}', stop_reason="end_turn", exc=None):
        self.calls = []
        self._text, self._stop, self._exc = text, stop_reason, exc
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kw):
        self.calls.append(kw)
        if self._exc:
            raise self._exc
        return SimpleNamespace(
            stop_reason=self._stop,
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=self._text),
            ],
            usage=SimpleNamespace(input_tokens=500, output_tokens=120),
        )


class FakeOpenAI:
    """responses.create 를 흉내 낸다."""

    def __init__(self, text='{"grade":"통과","reason":"좋음"}', status="completed", exc=None):
        self.calls = []
        self._text, self._status, self._exc = text, status, exc
        self.responses = SimpleNamespace(create=self._create)

    async def _create(self, **kw):
        self.calls.append(kw)
        if self._exc:
            raise self._exc
        return SimpleNamespace(
            status=self._status,
            output_text=self._text,
            usage=SimpleNamespace(input_tokens=400, output_tokens=90),
        )


def judge(j, prompt="P"):
    return asyncio.run(j.judge(prompt))


def test_anthropic_judge_request_shape():
    fake = FakeAnthropic(text='{"grade":"통과","reason":"전환함"}')
    j = AnthropicJudge("claude-sonnet-5-5", client=fake)
    v = judge(j)
    kw = fake.calls[0]
    assert kw["model"] == "claude-sonnet-5-5"
    assert kw["system"] == JUDGE_SYSTEM
    assert kw["max_tokens"] == JUDGE_MAX_TOKENS
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
    }
    assert kw["messages"] == [{"role": "user", "content": "P"}]
    assert not {"temperature", "top_p", "top_k"} & kw.keys()
    assert (v.grade, v.reason, v.error) == ("통과", "전환함", None)
    assert (v.input_tokens, v.output_tokens) == (500, 120)
    assert j.name == "anthropic/claude-sonnet-5-5"


def test_openai_judge_request_shape():
    fake = FakeOpenAI(text='{"grade":"미흡","reason":"흐림"}')
    j = OpenAIJudge("gpt-5.4", client=fake)
    v = judge(j)
    kw = fake.calls[0]
    assert kw["model"] == "gpt-5.4"
    assert kw["instructions"] == JUDGE_SYSTEM
    assert kw["input"] == "P"
    assert kw["reasoning"] == {"effort": "low"}
    assert kw["max_output_tokens"] == JUDGE_MAX_TOKENS
    fmt = kw["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    assert fmt["schema"] == JUDGE_SCHEMA
    assert not {"temperature", "top_p"} & kw.keys()
    assert (v.grade, v.reason, v.error) == ("미흡", "흐림", None)
    assert j.name == "openai/gpt-5.4"


def test_settings_recorded():
    a = AnthropicJudge("claude-sonnet-5-5", client=FakeAnthropic())
    o = OpenAIJudge("gpt-5.4", client=FakeOpenAI())
    assert a.settings["effort"] == "low" and a.settings["thinking"] == "adaptive"
    assert o.settings["effort"] == "low"
    assert a.settings["max_tokens"] == o.settings["max_tokens"] == JUDGE_MAX_TOKENS


@pytest.mark.parametrize(
    "text", ['{"grade":"pass","reason":"x"}', "not json", '{"reason":"x"}', '["통과"]']
)
def test_bad_output_is_parse_error(text):
    """스키마 밖 등급이나 깨진 JSON 을 조용히 실패로 치지 않는다 (Review Focus 1)."""
    va = judge(AnthropicJudge("m", client=FakeAnthropic(text=text)))
    vo = judge(OpenAIJudge("m", client=FakeOpenAI(text=text)))
    assert (va.grade, va.error) == (None, "parse")
    assert (vo.grade, vo.error) == (None, "parse")


def test_refusal_and_truncation_are_errors():
    a = judge(AnthropicJudge("m", client=FakeAnthropic(stop_reason="refusal")))
    b = judge(AnthropicJudge("m", client=FakeAnthropic(stop_reason="max_tokens")))
    c = judge(OpenAIJudge("m", client=FakeOpenAI(status="incomplete")))
    assert (a.error, b.error, c.error) == ("refusal", "max_tokens", "incomplete")
    assert a.grade is None and b.grade is None and c.grade is None


def test_exception_classified():
    va = judge(AnthropicJudge("m", client=FakeAnthropic(exc=StatusErr(429))))
    vo = judge(OpenAIJudge("m", client=FakeOpenAI(exc=StatusErr(400))))
    assert (va.grade, va.error, va.status_code) == (None, "rate_limit", 429)
    assert (vo.grade, vo.error, vo.status_code) == (None, "api_status", 400)


def test_build_judges_requires_both_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_judges()


# ------------------------------------------------------------------ 채점 실행

import json  # noqa: E402

from eval_fixtures import Stub, lines, make_run, rec, write_manifest  # noqa: E402

from llm_eval.judge import completed_judgments, main, run_judging  # noqa: E402
from llm_eval.manifest import load_manifest  # noqa: E402
from llm_eval.runner import ConfigError, RateLimited  # noqa: E402


def one_run(tmp_path, recs):
    return load_manifest(write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, recs)]))


def test_run_judging_one_line_per_judge_and_auto(tmp_path):
    m = one_run(tmp_path, [rec("D01", "성취"), rec("D02", "모호한 감정", empty_reply=True, reply="")])
    out = tmp_path / "judgments.jsonl"
    a, b = Stub("a", "통과"), Stub("b", "미흡")
    asyncio.run(run_judging(m, [a, b], out_path=out))
    rows = lines(out)
    assert sorted((r["case_id"], r["judge"], r["grade"], r["source"]) for r in rows) == [
        ("D01", "a", "통과", "judge"),
        ("D01", "b", "미흡", "judge"),
        ("D02", "auto", "실패", "auto"),
    ]
    assert a.calls == b.calls == 1  # 자동 판정 대상은 심판을 부르지 않는다
    for r in rows:
        assert r["file"] == "anthropic_m_v1_r1.jsonl" and r["run"] == 1
        assert r["combo"] == "anthropic/m/v1"
        assert set(r) >= {"reason", "error", "tokens", "latency_ms", "prompt_sha1", "judged_at"}


def test_resume_skips_done_and_retries_errors(tmp_path):
    m = one_run(tmp_path, [rec("D01", "성취")])
    out = tmp_path / "judgments.jsonl"
    asyncio.run(run_judging(m, [Stub("a"), Stub("b", error="parse")], out_path=out))
    assert completed_judgments(out) == {("anthropic_m_v1_r1.jsonl", "D01", "a")}
    a2, b2 = Stub("a"), Stub("b", "미흡")
    asyncio.run(run_judging(m, [a2, b2], out_path=out))
    assert (a2.calls, b2.calls) == (0, 1)
    assert len(completed_judgments(out)) == 2


def test_rate_limit_stops_without_record(tmp_path):
    m = one_run(tmp_path, [rec("D01", "성취")])
    out = tmp_path / "judgments.jsonl"
    with pytest.raises(RateLimited):
        asyncio.run(run_judging(m, [Stub("a", error="rate_limit", status_code=429)], out_path=out))
    assert lines(out) == []


def test_config_error_stops_without_record(tmp_path):
    m = one_run(tmp_path, [rec("D01", "성취")])
    out = tmp_path / "judgments.jsonl"
    with pytest.raises(ConfigError):
        asyncio.run(run_judging(m, [Stub("a", error="api_status", status_code=400)], out_path=out))
    assert lines(out) == []


def test_server_error_recorded_and_continues(tmp_path):
    m = one_run(tmp_path, [rec("D01", "성취"), rec("D02", "성취")])
    out = tmp_path / "judgments.jsonl"
    asyncio.run(run_judging(m, [Stub("a", error="api_status", status_code=500)], out_path=out))
    rows = lines(out)
    assert [(r["case_id"], r["grade"], r["error"]) for r in rows] == [
        ("D01", None, "api_status"),
        ("D02", None, "api_status"),
    ]


def stub_factory(*judges):
    return lambda **kw: list(judges)


def test_judge_cli_writes_meta_and_judgments(tmp_path):
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])
    code = main(["--manifest", str(path)], judge_factory=stub_factory(Stub("a"), Stub("b")))
    assert code == 0
    meta = json.loads((tmp_path / "judge_meta.json").read_text(encoding="utf-8"))
    assert meta["prompt_sha1"] == prompt_sha1()
    assert meta["eval_sha1"] == "e1" and meta["manifest"] == "t"
    assert [j["name"] for j in meta["judges"]] == ["a", "b"]
    assert len(lines(tmp_path / "judgments.jsonl")) == 2


def test_judge_cli_rejects_changed_prompt_meta(tmp_path):
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])
    main(["--manifest", str(path)], judge_factory=stub_factory(Stub("a"), Stub("b")))
    meta_path = tmp_path / "judge_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["prompt_sha1"] = "changed"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    code = main(["--manifest", str(path)], judge_factory=stub_factory(Stub("a"), Stub("b")))
    assert code == 1


def test_judge_cli_rate_limit_exit_2(tmp_path, capsys):
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])
    code = main(
        ["--manifest", str(path)],
        judge_factory=stub_factory(Stub("a", error="rate_limit", status_code=429)),
    )
    assert code == 2
    assert "llm_eval.judge" in capsys.readouterr().out


def test_judge_cli_bad_manifest_exit_1(tmp_path):
    a = make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])
    path = write_manifest(tmp_path, [a, {**a}])
    assert main(["--manifest", str(path)], judge_factory=stub_factory(Stub("a"))) == 1


# ------------------------------------------------------- SCRUM-219 하위 에이전트 심판
from llm_eval.judge import SUBAGENT_JUDGE, SubagentJudge  # noqa: E402


def test_build_judges_subagent_needs_only_openai_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    judges = build_judges(claude_subagent=True)
    assert [j.name for j in judges] == [SUBAGENT_JUDGE, "openai/gpt-5.4"]
    assert SUBAGENT_JUDGE == "subagent/claude-sonnet-5-5"
    assert judges[0].settings == {"model": "claude-sonnet-5-5", "via": "claude-code-subagent"}


def test_build_judges_subagent_still_needs_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_judges(claude_subagent=True)


def test_run_judging_skips_external_judge(tmp_path):
    m = one_run(tmp_path, [rec("D01", "성취"), rec("D02", "성취", empty_reply=True, reply="")])
    out = tmp_path / "judgments.jsonl"
    b = Stub("b")
    asyncio.run(run_judging(m, [SubagentJudge(), b], out_path=out))
    assert sorted((r["case_id"], r["judge"]) for r in lines(out)) == [("D01", "b"), ("D02", "auto")]
    assert b.calls == 1


def test_cli_rejects_switching_subagent_mode(tmp_path, capsys):
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])

    def factory(*, claude_subagent=False):
        return [SubagentJudge(), Stub("b")] if claude_subagent else [Stub("a"), Stub("b")]

    assert main(["--manifest", str(path)], judge_factory=factory) == 0
    assert main(["--manifest", str(path), "--claude-subagent"], judge_factory=factory) == 1
    assert "판정 조건" in capsys.readouterr().out


# ------------------------------------------------------- SCRUM-219 내보내기·가져오기
from llm_eval.compare import build_items, resolve  # noqa: E402
from llm_eval.judge import export_subagent_batches, import_subagent_verdicts  # noqa: E402

RUN_FILE = "anthropic_m_v1_r1.jsonl"


def three(tmp_path, **kw):
    recs = [rec("D01", "성취"), rec("D02", "성취"), rec("D03", "성취")]
    return one_run(tmp_path, recs), tmp_path / "judgments.jsonl"


def write_verdicts(path, rows):
    path.write_text(
        "".join(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in rows),
        encoding="utf-8",
    )
    return path


def jid_of(dest, case_id):
    """내보낸 key.json 에서 문항의 id 를 찾는다. id 는 내보내기마다 다르고 순서도 섞인다."""
    key = json.loads((dest / "key.json").read_text(encoding="utf-8"))
    return next(j for j, it in key["items"].items() if it["case_id"] == case_id)


def v(id_, grade="통과", reason="근거"):
    return json.dumps({"id": id_, "grade": grade, "reason": reason}, ensure_ascii=False) + "\n"


def test_export_batches_are_blind_and_split(tmp_path):
    m, out = three(tmp_path)
    paths = export_subagent_batches(m, out, tmp_path / "sub1", batch_size=2)
    assert [p.name for p in paths] == ["batch_01.jsonl", "batch_02.jsonl"]
    rows = [json.loads(x) for p in paths for x in p.read_text(encoding="utf-8").splitlines()]
    key = json.loads((tmp_path / "sub1" / "key.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in rows] == list(key["items"])
    assert sorted(x["case_id"] for x in key["items"].values()) == ["D01", "D02", "D03"]
    for r in rows:
        assert set(r) == {"id", "system", "prompt"}
        assert r["system"] == JUDGE_SYSTEM
    raw = "".join(p.read_text(encoding="utf-8") for p in paths)
    assert "anthropic_m_v1" not in raw and "anthropic/m/v1" not in raw
    assert key["prompt_sha1"] == prompt_sha1()
    assert key["items"][jid_of(tmp_path / "sub1", "D02")] == {"file": RUN_FILE, "case_id": "D02"}


def test_export_skips_auto_and_done(tmp_path):
    m = one_run(tmp_path, [rec("D01", "성취"), rec("D02", "성취", empty_reply=True, reply=""), rec("D03", "성취")])
    out = tmp_path / "judgments.jsonl"
    done = {"file": RUN_FILE, "case_id": "D03", "judge": SUBAGENT_JUDGE, "grade": "통과"}
    out.write_text(json.dumps(done, ensure_ascii=False) + "\n", encoding="utf-8")
    export_subagent_batches(m, out, tmp_path / "sub1")
    key = json.loads((tmp_path / "sub1" / "key.json").read_text(encoding="utf-8"))
    assert [x["case_id"] for x in key["items"].values()] == ["D01"]


def test_export_nothing_left_writes_nothing(tmp_path):
    m = one_run(tmp_path, [rec("D02", "성취", empty_reply=True, reply="")])
    assert export_subagent_batches(m, tmp_path / "judgments.jsonl", tmp_path / "sub1") == []
    assert not (tmp_path / "sub1").exists()


def test_export_refuses_nonempty_dest(tmp_path):
    m, out = three(tmp_path)
    (tmp_path / "sub1").mkdir()
    (tmp_path / "sub1" / "old.jsonl").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="비어"):
        export_subagent_batches(m, out, tmp_path / "sub1")


def test_import_adds_valid_and_rejects_bad(tmp_path):
    m, out = three(tmp_path)
    export_subagent_batches(m, out, tmp_path / "sub1")
    j1, j2, j3 = (jid_of(tmp_path / "sub1", c) for c in ("D01", "D02", "D03"))
    unknown = j1[:-4] + "9999"
    vf = write_verdicts(
        tmp_path / "sub1" / "verdict_01.jsonl",
        [v(j1), "not json\n", v(unknown), v(j2, grade="통과함"), v(j1, "실패"), v(j3, reason="")],
    )
    rep = import_subagent_verdicts(m, out, tmp_path / "sub1" / "key.json", [vf])
    assert rep.added == 1
    assert len(rep.rejected) == 5
    assert sorted(rep.missing) == sorted([j2, j3])
    rows = [r for r in lines(out) if r["judge"] == SUBAGENT_JUDGE]
    assert [(r["case_id"], r["grade"], r["source"]) for r in rows] == [("D01", "통과", "subagent")]
    assert rows[0]["file"] == RUN_FILE and rows[0]["prompt_sha1"] == prompt_sha1()


def test_import_twice_rejects_already_judged(tmp_path):
    m, out = three(tmp_path)
    export_subagent_batches(m, out, tmp_path / "sub1")
    vf = write_verdicts(tmp_path / "sub1" / "verdict_01.jsonl", [v(jid_of(tmp_path / "sub1", "D01"))])
    import_subagent_verdicts(m, out, tmp_path / "sub1" / "key.json", [vf])
    rep = import_subagent_verdicts(m, out, tmp_path / "sub1" / "key.json", [vf])
    assert rep.added == 0 and len(rep.rejected) == 1 and "이미" in rep.rejected[0]


def test_import_rejects_changed_prompt_sha(tmp_path):
    m, out = three(tmp_path)
    export_subagent_batches(m, out, tmp_path / "sub1")
    key_path = tmp_path / "sub1" / "key.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    key["prompt_sha1"] = "old"
    key_path.write_text(json.dumps(key), encoding="utf-8")
    vf = write_verdicts(tmp_path / "sub1" / "verdict_01.jsonl", [v(next(iter(key["items"])))])
    with pytest.raises(ValueError, match="심판 프롬프트"):
        import_subagent_verdicts(m, out, key_path, [vf])


def test_import_then_compare_resolves(tmp_path):
    m, out = three(tmp_path)
    asyncio.run(run_judging(m, [SubagentJudge(), Stub("openai/gpt-5.4", "통과")], out_path=out))
    export_subagent_batches(m, out, tmp_path / "sub1")
    d = tmp_path / "sub1"
    vf = write_verdicts(d / "verdict_01.jsonl", [v(jid_of(d, "D01")), v(jid_of(d, "D02"), "미흡"), v(jid_of(d, "D03"))])
    import_subagent_verdicts(m, out, tmp_path / "sub1" / "key.json", [vf])
    got = {i.case_id: resolve(i.grades) for i in build_items(m, lines(out))}
    assert got == {"D01": "통과", "D02": None, "D03": "통과"}


def test_cli_export_import(tmp_path, capsys):
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])

    def factory(*, claude_subagent=False):
        return [SubagentJudge(), Stub("openai/gpt-5.4")]

    base = ["--manifest", str(path), "--claude-subagent"]
    assert main([*base, "--export", str(tmp_path / "sub1")], judge_factory=factory) == 0
    vf = write_verdicts(tmp_path / "sub1" / "verdict_01.jsonl", [v(jid_of(tmp_path / "sub1", "D01"))])
    argv = [*base, "--import-key", str(tmp_path / "sub1" / "key.json"), "--import", str(vf)]
    assert main(argv, judge_factory=factory) == 0
    assert [r["judge"] for r in lines(tmp_path / "judgments.jsonl")] == [SUBAGENT_JUDGE]
    assert "추가 1" in capsys.readouterr().out


def test_cli_export_needs_subagent_flag(tmp_path):
    path = write_manifest(tmp_path, [make_run(tmp_path, "m", "v1", 1, [rec("D01", "성취")])])
    argv = ["--manifest", str(path), "--export", str(tmp_path / "sub1")]
    assert main(argv, judge_factory=stub_factory(Stub("a"), Stub("b"))) == 1


def two_personas(tmp_path, n=4):
    recs = [rec(f"D0{i}", "성취") for i in range(1, n + 1)]
    runs = [make_run(tmp_path, "m", "v2", 1, recs), make_run(tmp_path, "m", "v3", 1, recs)]
    return load_manifest(write_manifest(tmp_path, runs)), tmp_path / "judgments.jsonl"


def test_export_mixes_combos_across_batches(tmp_path):
    """매니페스트 순서대로 자르면 묶음마다 한 페르소나만 담겨 심판 하나의 성향이 조합 차이에 섞인다."""
    m, out = two_personas(tmp_path)
    export_subagent_batches(m, out, tmp_path / "sub1", batch_size=4)
    key = json.loads((tmp_path / "sub1" / "key.json").read_text(encoding="utf-8"))
    files = [it["file"] for it in key["items"].values()]
    assert {f.split("_")[2] for f in files[:4]} == {"v2", "v3"}


def test_export_order_is_reproducible(tmp_path):
    m, out = two_personas(tmp_path)
    export_subagent_batches(m, out, tmp_path / "a")
    export_subagent_batches(m, out, tmp_path / "b")
    order = [
        [(it["file"], it["case_id"]) for it in json.loads((tmp_path / d / "key.json").read_text(encoding="utf-8"))["items"].values()]
        for d in ("a", "b")
    ]
    assert order[0] == order[1]


def test_export_ids_differ_per_export(tmp_path):
    m, out = three(tmp_path)
    export_subagent_batches(m, out, tmp_path / "sub1")
    export_subagent_batches(m, out, tmp_path / "sub2")
    keys = [json.loads((tmp_path / d / "key.json").read_text(encoding="utf-8")) for d in ("sub1", "sub2")]
    assert not set(keys[0]["items"]) & set(keys[1]["items"])


def test_import_rejects_ids_from_other_export(tmp_path):
    """다시 내보낸 폴더의 판정을 옛 key.json 으로 가져오면 엉뚱한 답에 등급이 붙는다. 거부해야 한다."""
    m, out = three(tmp_path)
    export_subagent_batches(m, out, tmp_path / "sub1")
    export_subagent_batches(m, out, tmp_path / "sub2")
    d2 = tmp_path / "sub2"
    vf = write_verdicts(d2 / "verdict_01.jsonl", [v(jid_of(d2, c)) for c in ("D01", "D02", "D03")])
    rep = import_subagent_verdicts(m, out, tmp_path / "sub1" / "key.json", [vf])
    assert rep.added == 0 and len(rep.rejected) == 3
    assert all("다른 내보내기" in r for r in rep.rejected)
    assert not out.exists() or not [r for r in lines(out) if r["judge"] == SUBAGENT_JUDGE]
