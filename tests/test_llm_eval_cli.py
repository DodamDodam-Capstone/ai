"""평가 CLI (python -m llm_eval.run). 가짜 엔진 팩토리를 주입해 API 키 없이 돈다."""

from __future__ import annotations

import json

import pytest

from core.interfaces import LLMEngine, LLMResult
from llm_eval.run import main


class Fake(LLMEngine):
    name = "fake"

    def __init__(self, model, fail_on=None, kind="api_status"):
        self.model = model
        self.fail_on = fail_on or set()
        self.kind = kind

    @property
    def settings(self):
        return {"provider": "fake", "timeout_s": 30.0, "max_retries": 0}

    async def generate(self, **kw):
        if kw["user_utterance"] in self.fail_on:
            return LLMResult(text="", model=self.model, raw={}, error=self.kind)
        return LLMResult(
            text="그랬구나.", input_tokens=10, output_tokens=3, model=self.model,
            raw={"ttft_ms": 5.0},
        )  # fmt: skip


M01_UTTERANCE = "그냥 들어 줘."


def factory(**engine_kw):
    calls = []

    def build(provider, model, **kw):
        calls.append((provider, model, kw))
        return Fake(model, **engine_kw)

    build.calls = calls
    return build


def outputs(tmp_path):
    jsonl = sorted(tmp_path.glob("*.jsonl"))
    return jsonl, sorted(tmp_path.glob("*_meta.json")), sorted(tmp_path.glob("*_summary.json"))


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_cli_runs_only_selected(tmp_path):
    build = factory()
    code = main(["openai", "m1", "--only", "D01,M01", "--out-dir", str(tmp_path)], engine_factory=build)
    assert code == 0
    jsonl, meta, summary = outputs(tmp_path)
    assert len(jsonl) == len(meta) == len(summary) == 1
    assert jsonl[0].name.startswith("openai_m1_")
    assert [r["case_id"] for r in lines(jsonl[0])] == ["D01", "M01"]
    assert build.calls == [("openai", "m1", {"max_retries": 0})]
    m = json.loads(meta[0].read_text(encoding="utf-8"))
    assert m["eval_set"]["version"] == "v1.0.0"
    assert m["checkers"] == {"input": ["rule_v1"], "output": ["rule_v1", "readability_v1"]}
    assert len(m["runs"]) == 1
    s = json.loads(summary[0].read_text(encoding="utf-8"))
    assert s["n_cases"] == 2


def test_cli_reasoning_effort_passed(tmp_path):
    build = factory()
    main(
        ["openai", "m1", "--only", "D01", "--reasoning-effort", "minimal", "--out-dir", str(tmp_path)],
        engine_factory=build,
    )  # fmt: skip
    assert build.calls[0][2] == {"max_retries": 0, "reasoning_effort": "minimal"}


def test_cli_model_name_sanitized(tmp_path):
    main(["anthropic", "org/model:1", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=factory())
    assert outputs(tmp_path)[0][0].name.startswith("anthropic_org-model-1_")


def test_cli_model_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "envm")
    build = factory()
    assert main(["openai", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=build) == 0
    assert build.calls[0][1] == "envm"


def test_cli_missing_model_exit_1(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert main(["openai", "--out-dir", str(tmp_path)], engine_factory=factory()) == 1
    assert list(tmp_path.iterdir()) == []


def test_cli_unknown_only_id_exit_1(tmp_path):
    assert main(["openai", "m1", "--only", "Z99", "--out-dir", str(tmp_path)], engine_factory=factory()) == 1


def test_cli_rate_limit_exit_2(tmp_path, capsys):
    build = factory(fail_on={M01_UTTERANCE}, kind="rate_limit")
    code = main(["openai", "m1", "--only", "D01,M01", "--out-dir", str(tmp_path)], engine_factory=build)
    assert code == 2
    jsonl, meta, _ = outputs(tmp_path)
    assert [r["case_id"] for r in lines(jsonl[0])] == ["D01"]
    assert "--resume" in capsys.readouterr().out
    assert json.loads(meta[0].read_text(encoding="utf-8"))["runs"][0]["status"] == "rate_limited"


def test_cli_missing_key_exit_1(tmp_path):
    def build(provider, model, **kw):
        raise ValueError("OPENAI_API_KEY 가 없습니다")

    assert main(["openai", "m1", "--out-dir", str(tmp_path)], engine_factory=build) == 1
    assert list(tmp_path.iterdir()) == []


def test_cli_resume_appends(tmp_path):
    first = factory(fail_on={M01_UTTERANCE})
    main(["openai", "m1", "--only", "D01,M01", "--out-dir", str(tmp_path)], engine_factory=first)
    jsonl = outputs(tmp_path)[0][0]
    code = main(["openai", "m1", "--only", "D01,M01", "--resume", str(jsonl)], engine_factory=factory())
    assert code == 0
    assert [r["case_id"] for r in lines(jsonl)] == ["D01", "M01", "M01"]
    _, meta, summary = outputs(tmp_path)
    assert len(json.loads(meta[0].read_text(encoding="utf-8"))["runs"]) == 2
    assert json.loads(summary[0].read_text(encoding="utf-8"))["n_error"] == 0


def test_cli_resume_rejects_other_model(tmp_path):
    main(["openai", "m1", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=factory())
    jsonl = outputs(tmp_path)[0][0]
    assert main(["openai", "m2", "--resume", str(jsonl)], engine_factory=factory()) == 1


def test_cli_rejects_gemini(tmp_path):
    with pytest.raises(SystemExit):
        main(["gemini", "g1", "--out-dir", str(tmp_path)], engine_factory=factory())


def test_cli_dotted_model_name_files(tmp_path):
    jsonl_dir = tmp_path
    main(["openai", "x-5.1", "--only", "D01", "--out-dir", str(jsonl_dir)], engine_factory=factory())
    jsonl, meta, summary = outputs(tmp_path)
    stem = jsonl[0].stem
    assert meta[0].name == f"{stem}_meta.json"
    assert summary[0].name == f"{stem}_summary.json"
