"""평가 CLI (python -m llm_eval.run). 가짜 엔진 팩토리를 주입해 API 키 없이 돈다."""

from __future__ import annotations

import json
import shlex

import pytest

from core.interfaces import LLMEngine, LLMResult
from llm_eval.dataset import DEFAULT_EVAL_SET, eval_set_version
from llm_eval.run import main


class Fake(LLMEngine):
    name = "fake"

    def __init__(self, model, fail_on=None, kind="api_status", status=None, reasoning_effort=None):
        self.model = model
        self.fail_on = fail_on or set()
        self.kind = kind
        self.status = status
        self.reasoning_effort = reasoning_effort

    @property
    def settings(self):
        return {
            "provider": "fake",
            "reasoning_effort": self.reasoning_effort,
            "timeout_s": 30.0,
            "max_retries": 0,
        }

    async def generate(self, **kw):
        if kw["user_utterance"] in self.fail_on or "*" in self.fail_on:
            raw = {"error_detail": {"type": "X", "status_code": self.status}}
            return LLMResult(text="", model=self.model, raw=raw, error=self.kind)
        return LLMResult(
            text="그랬구나.", input_tokens=10, output_tokens=3, model=self.model,
            raw={"ttft_ms": 5.0},
        )  # fmt: skip


M01_UTTERANCE = "그냥 들어 줘."


def factory(**engine_kw):
    calls = []

    def build(provider, model, **kw):
        calls.append((provider, model, kw))
        return Fake(model, reasoning_effort=kw.get("reasoning_effort"), **engine_kw)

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
    assert m["eval_set"]["version"] == eval_set_version(DEFAULT_EVAL_SET)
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


def test_printed_resume_command_works(tmp_path, capsys):
    # 출력된 이어하기 명령을 그대로 붙여 넣으면 같은 조건(추론 강도·사례 범위)으로 이어져야 한다.
    first = factory(fail_on={M01_UTTERANCE}, kind="rate_limit")
    argv = ["openai", "m1", "--reasoning-effort", "minimal", "--only", "D01,M01", "--out-dir", str(tmp_path)]
    assert main(argv, engine_factory=first) == 2
    cmd = next(line for line in capsys.readouterr().out.splitlines() if "--resume" in line)
    words = shlex.split(cmd)
    assert words[:3] == ["python", "-m", "llm_eval.run"]
    assert main(words[3:], engine_factory=factory()) == 0
    jsonl = outputs(tmp_path)[0][0]
    assert [r["case_id"] for r in lines(jsonl)] == ["D01", "M01"]


def test_cli_resume_missing_meta_exit_1(tmp_path, capsys):
    missing = tmp_path / "nothing.jsonl"
    assert main(["openai", "m1", "--resume", str(missing)], engine_factory=factory()) == 1
    assert "nothing" in capsys.readouterr().out


def test_cli_bad_data_path_exit_1(tmp_path):
    code = main(["openai", "m1", "--data", str(tmp_path / "x.md"), "--out-dir", str(tmp_path)], engine_factory=factory())
    assert code == 1


def test_cli_config_error_exit_1(tmp_path, capsys):
    build = factory(fail_on={"*"}, kind="api_status", status=401)
    assert main(["openai", "m1", "--only", "D01,M01", "--out-dir", str(tmp_path)], engine_factory=build) == 1
    jsonl, meta, _ = outputs(tmp_path)
    assert not jsonl or lines(jsonl[0]) == []
    assert json.loads(meta[0].read_text(encoding="utf-8"))["runs"][0]["status"] == "config_error"
    assert "401" in capsys.readouterr().out


def test_cli_all_errors_exit_1(tmp_path):
    build = factory(fail_on={"*"}, kind="timeout")
    assert main(["openai", "m1", "--only", "D01,M01", "--out-dir", str(tmp_path)], engine_factory=build) == 1
    assert len(outputs(tmp_path)[2]) == 1  # 요약은 남긴다


def test_run_entries_record_commit_and_persona(tmp_path):
    main(["openai", "m1", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=factory())
    run_entry = json.loads(outputs(tmp_path)[1][0].read_text(encoding="utf-8"))["runs"][0]
    assert set(run_entry) >= {"git_commit", "persona_sha1", "status"}


def test_unpriced_warning_says_not_computed(tmp_path, capsys):
    main(["openai", "nobody-knows", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=factory())
    out = capsys.readouterr().out
    assert "PRICING" in out and "계산하지 않았" in out


# --------------------------------------------------------------- 페르소나 (SCRUM-213)


def test_cli_persona_v0_used(tmp_path):
    argv = ["openai", "m1", "--only", "D01", "--persona", "v0", "--out-dir", str(tmp_path)]
    assert main(argv, engine_factory=factory()) == 0
    jsonl, meta, _ = outputs(tmp_path)
    assert "_v0_" in jsonl[0].name
    assert {r["persona"] for r in lines(jsonl[0])} == {"v0"}
    assert json.loads(meta[0].read_text(encoding="utf-8"))["persona"] == "v0"


def test_cli_default_persona_v2_in_filename(tmp_path):
    main(["openai", "m1", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=factory())
    assert outputs(tmp_path)[0][0].name.startswith("openai_m1_v2_")


def test_cli_v0_and_v1_runs_do_not_share_files(tmp_path):
    # 같은 초에 시작해도 두 버전의 결과가 한 파일에 섞이면 안 된다.
    for p in ("v0", "v1"):
        main(["openai", "m1", "--only", "D01", "--persona", p, "--out-dir", str(tmp_path)], engine_factory=factory())
    jsonl, meta, _ = outputs(tmp_path)
    assert len(jsonl) == len(meta) == 2


def test_cli_resume_rejects_other_persona(tmp_path, capsys):
    build = factory(fail_on={M01_UTTERANCE}, kind="rate_limit")
    argv = ["openai", "m1", "--only", "D01,M01", "--persona", "v0", "--out-dir", str(tmp_path)]
    assert main(argv, engine_factory=build) == 2
    jsonl = outputs(tmp_path)[0][0]
    capsys.readouterr()
    assert main(["openai", "m1", "--only", "D01,M01", "--resume", str(jsonl)], engine_factory=factory()) == 1
    assert "persona" in capsys.readouterr().out


def test_printed_resume_command_keeps_persona(tmp_path, capsys):
    build = factory(fail_on={M01_UTTERANCE}, kind="rate_limit")
    argv = ["openai", "m1", "--only", "D01,M01", "--persona", "v0", "--out-dir", str(tmp_path)]
    assert main(argv, engine_factory=build) == 2
    cmd = next(line for line in capsys.readouterr().out.splitlines() if "--resume" in line)
    words = shlex.split(cmd)
    i = words.index("--persona")
    assert words[i + 1] == "v0"
    assert main(words[3:], engine_factory=factory()) == 0
    assert {r["persona"] for r in lines(outputs(tmp_path)[0][0])} == {"v0"}


def test_cli_resume_old_meta_without_persona_exit_1(tmp_path, capsys):
    # SCRUM-212 시절 결과는 메타에 persona 이름이 없다. traceback 없이 거부한다.
    main(["openai", "m1", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=factory())
    jsonl, meta, _ = outputs(tmp_path)
    m = json.loads(meta[0].read_text(encoding="utf-8"))
    del m["persona"]
    meta[0].write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    assert main(["openai", "m1", "--resume", str(jsonl[0])], engine_factory=factory()) == 1
    assert "persona" in capsys.readouterr().out


def test_cli_unknown_persona_rejected(tmp_path):
    with pytest.raises(SystemExit):
        main(["openai", "m1", "--persona", "v9", "--out-dir", str(tmp_path)], engine_factory=factory())


# ------------------------------------------------------- SCRUM-215 사고·effort·분할


class TunedFake(Fake):
    """thinking·effort 를 settings 에 남기는 가짜 (Anthropic 어댑터 흉내)."""

    def __init__(self, model, thinking="disabled", effort=None):
        super().__init__(model)
        self.thinking = thinking
        self.effort = effort

    @property
    def settings(self):
        return {"provider": "fake", "thinking": self.thinking, "effort": self.effort}


def tuned_factory():
    calls = []

    def build(provider, model, **kw):
        calls.append(kw)
        return TunedFake(model, thinking=kw.get("thinking", "disabled"), effort=kw.get("effort"))

    build.calls = calls
    return build


def test_thinking_effort_passed_to_factory(tmp_path):
    build = tuned_factory()
    argv = ["anthropic", "m1", "--only", "D01", "--thinking", "adaptive", "--effort", "low",
            "--out-dir", str(tmp_path)]  # fmt: skip
    assert main(argv, engine_factory=build) == 0
    assert build.calls == [{"max_retries": 0, "thinking": "adaptive", "effort": "low"}]


def test_no_settings_flags_means_no_kwargs(tmp_path):
    build = tuned_factory()
    assert main(["anthropic", "m1", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=build) == 0
    assert build.calls == [{"max_retries": 0}]


def test_split_dev_runs_only_dev_cases(tmp_path):
    """지금 평가셋으로 만든 분할 파일을 쓴다. 커밋된 scrum215.json 은 v1.1.0 기준이다 (SCRUM-219)."""
    from llm_eval.split import write_split

    split = tmp_path / "split.json"
    data = write_split(split, DEFAULT_EVAL_SET, seed=215)
    build = tuned_factory()
    argv = ["anthropic", "m1", "--split", "dev", "--split-file", str(split), "--out-dir", str(tmp_path)]
    assert main(argv, engine_factory=build) == 0
    jsonl, _, _ = outputs(tmp_path)
    assert [r["case_id"] for r in lines(jsonl[0])] == data["dev"]


def test_split_file_for_other_eval_set_exit_1(tmp_path, capsys):
    from llm_eval.split import write_split

    other = tmp_path / "other.md"
    other.write_text(DEFAULT_EVAL_SET.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    split = tmp_path / "split.json"
    write_split(split, other, seed=1)
    argv = ["anthropic", "m1", "--split", "dev", "--split-file", str(split), "--out-dir", str(tmp_path)]
    assert main(argv, engine_factory=tuned_factory()) == 1
    assert "다른 평가셋" in capsys.readouterr().out


def test_split_and_only_are_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        main(["anthropic", "m1", "--only", "D01", "--split", "dev", "--out-dir", str(tmp_path)],
             engine_factory=tuned_factory())  # fmt: skip


def test_resume_command_keeps_split_and_settings():
    from pathlib import Path

    from llm_eval.run import _parser, _resume_command

    args = _parser().parse_args(
        ["anthropic", "m1", "--split", "dev", "--thinking", "adaptive", "--effort", "low"]
    )
    cmd = _resume_command(args, "m1", Path("x.jsonl"))
    assert "--split dev" in cmd
    assert "--thinking adaptive" in cmd
    assert "--effort low" in cmd


def test_settings_tag():
    from llm_eval.runner import settings_tag

    assert settings_tag({"thinking": "disabled"}) == ""
    assert settings_tag({"thinking": False}) == ""
    assert settings_tag({"thinking": "disabled", "effort": None}) == ""
    assert settings_tag({"thinking": "disabled", "effort": "high"}) == "disabled-high"
    assert settings_tag({"thinking": "adaptive", "effort": None}) == "adaptive-default"
    assert settings_tag({"thinking": "adaptive", "effort": "low"}) == "adaptive-low"


def test_result_file_name_has_tag(tmp_path):
    argv = ["anthropic", "m1", "--only", "D01", "--thinking", "adaptive", "--effort", "low",
            "--out-dir", str(tmp_path)]  # fmt: skip
    assert main(argv, engine_factory=tuned_factory()) == 0
    jsonl, _, _ = outputs(tmp_path)
    assert "_v2_adaptive-low_" in jsonl[0].name


def test_result_file_name_without_tag(tmp_path):
    assert main(["anthropic", "m1", "--only", "D01", "--out-dir", str(tmp_path)], engine_factory=tuned_factory()) == 0
    jsonl, _, _ = outputs(tmp_path)
    assert jsonl[0].name.startswith("anthropic_m1_v2_2")


@pytest.mark.parametrize("flag", [["--thinking", "adaptive"], ["--effort", "high"]])
def test_openai_rejects_anthropic_only_flags(tmp_path, capsys, flag):
    # OpenAI 어댑터는 이 인자를 버리므로, 받으면 지정한 조건과 다른 결과가 조용히 쌓인다.
    build = factory()
    code = main(["openai", "m1", "--only", "D01", "--out-dir", str(tmp_path), *flag], engine_factory=build)
    assert code == 1
    assert build.calls == []
    assert "anthropic" in capsys.readouterr().out
