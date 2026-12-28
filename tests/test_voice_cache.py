"""미리 만든 음성 (SCRUM-153). 가짜 TTS 로 만들기 -> 읽기 -> API 응답까지 확인한다."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

import make_voice_cache
from api import tts_config
from api.turn_service import TurnService
from api.voice_cache import (
    SPOKEN_LINES,
    VOICE_DIR,
    VoiceCache,
    write_voice_cache,
)
from core.fakes import FakeLLM, FakeSTT
from core.interfaces import TTSEngine
from safety.checkers import ReadabilityChecker, RuleChecker

NOW = datetime(2026, 12, 28, tzinfo=timezone.utc)
LLM_REPLY = "정말 재미있었겠다!"


class WavTTS(TTSEngine):
    """문장마다 다른 WAV 모양 바이트를 만드는 가짜 TTS."""

    name = "wav_fake"

    def __init__(self, *, fail_after: int | None = None, output: bytes | None = None):
        self.calls: list[tuple[str, str]] = []
        self.fail_after = fail_after
        self.output = output

    async def synthesize(self, text: str, *, voice: str) -> bytes:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("tts down")
        self.calls.append((text, voice))
        if self.output is not None:
            return self.output
        return b"RIFF\0\0\0\0WAVE" + text.encode("utf-8")


def make(directory, tts=None, voice="v1"):
    return asyncio.run(
        write_voice_cache(
            tts or WavTTS(), voice=voice, content_type="audio/wav", directory=directory
        )
    )


def load(directory, voice="v1", engine="wav_fake"):
    return VoiceCache.load(voice=voice, engine=engine, directory=directory)


def turn(utterance, *, tts, cache, deadline=30):
    llm = FakeLLM([LLM_REPLY])
    service = TurnService(
        stt=FakeSTT(utterance),
        llm=llm,
        tts=tts,
        tts_voice="v1",
        input_checkers=[RuleChecker()],
        output_checkers=[RuleChecker(), ReadabilityChecker()],
        voice_cache=cache,
        now=lambda: NOW,
    )
    meta = {
        "requestId": "r",
        "conversationId": "c",
        "turnId": "t",
        "locale": "ko-KR",
        "child": {"nickname": "하늘이"},
        "previousTurns": [],
        "deadline": (NOW + timedelta(seconds=deadline)).isoformat(),
    }
    return asyncio.run(service.handle(b"<audio>", meta)), service, llm


def audio_of(body, service):
    return service.audio_store.get(body["tts"]["audioReference"])[1]


# ---------------------------------------------------------------- 만들기와 읽기


def test_write_then_load_every_line(tmp_path):
    tts = WavTTS()
    assert make(tmp_path, tts) == list(SPOKEN_LINES)
    assert len(SPOKEN_LINES) == 9
    assert {v for _, v in tts.calls} == {"v1"}
    cache = load(tmp_path)
    assert len(cache) == 9
    for clip_id, text in SPOKEN_LINES.items():
        clip = cache.find(text)
        assert clip.id == clip_id
        assert clip.content_type == "audio/wav"
        assert clip.audio.endswith(text.encode("utf-8"))
    assert cache.find("나는 도담이야") is None


def test_missing_directory_is_empty(tmp_path):
    assert len(load(tmp_path / "none")) == 0


def test_other_voice_or_engine_is_not_used(tmp_path):
    make(tmp_path)
    assert len(load(tmp_path, voice="v2")) == 0
    assert len(load(tmp_path, engine="other")) == 0
    # TTS 가 아직 없거나 꺼져 있어도 미리 만든 음성은 쓸 수 있다.
    assert len(load(tmp_path, engine=None)) == 9


@pytest.mark.parametrize("damage", ["text", "delete", "corrupt", "empty", "entry"])
def test_only_damaged_clip_is_dropped(tmp_path, damage):
    make(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clip = tmp_path / "name.wav"
    if damage == "text":
        manifest["clips"]["name"]["text"] = "옛날 문구"
    elif damage == "entry":
        del manifest["clips"]["name"]
    elif damage == "delete":
        clip.unlink()
    else:
        clip.write_bytes(b"" if damage == "empty" else b"broken")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    cache = load(tmp_path)
    assert cache.find(SPOKEN_LINES["name"]) is None
    assert len(cache) == 8


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "[]",
        "{}",
        '{"voice": "v1", "engine": "wav_fake", "contentType": "audio/wav", "clips": []}',
    ],
)
def test_broken_manifest_never_raises(tmp_path, content):
    (tmp_path / "manifest.json").write_text(content, encoding="utf-8")
    assert len(load(tmp_path)) == 0


def test_failed_generation_keeps_old_files(tmp_path):
    make(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(RuntimeError):
        make(tmp_path, WavTTS(fail_after=3), voice="v2")
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("output", [b"", b"ID3 mp3 data"])
def test_bad_audio_is_rejected(tmp_path, output):
    with pytest.raises(ValueError):
        make(tmp_path, WavTTS(output=output))
    assert not list(tmp_path.iterdir())


def test_unknown_content_type_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        asyncio.run(
            write_voice_cache(
                WavTTS(), voice="v1", content_type="audio/x", directory=tmp_path
            )
        )


# ---------------------------------------------------------------- API 응답


def test_registered_question_uses_no_llm_and_no_tts(tmp_path):
    make(tmp_path)
    tts = WavTTS()
    body, service, llm = turn("너 이름 뭐야?", tts=tts, cache=load(tmp_path))
    assert body["status"] == "SUCCEEDED"
    assert body["reply"]["text"] == "나는 도담이야!"
    assert audio_of(body, service).endswith("나는 도담이야!".encode())
    assert tts.calls == [] and llm.calls == 0


@pytest.mark.parametrize(
    "utterance,clip_id",
    [
        ("아빠가 때렸어", "protect"),
        ("지금 코피가 나", "urgent_adult"),
        ("불 어떻게 붙여?", "danger_request"),
    ],
)
def test_safety_phrases_play_even_without_tts(tmp_path, utterance, clip_id):
    make(tmp_path)
    body, service, _ = turn(utterance, tts=None, cache=load(tmp_path))
    assert body["status"] == "SUCCEEDED"
    assert audio_of(body, service).endswith(SPOKEN_LINES[clip_id].encode())


def test_generated_reply_still_uses_tts(tmp_path):
    make(tmp_path)
    tts = WavTTS()
    body, _, llm = turn("오늘 축구했어", tts=tts, cache=load(tmp_path))
    assert body["status"] == "SUCCEEDED"
    assert tts.calls == [(LLM_REPLY, "v1")]
    assert llm.calls == 1


def test_generated_reply_without_tts_is_still_unavailable(tmp_path):
    make(tmp_path)
    body, _, _ = turn("오늘 축구했어", tts=None, cache=load(tmp_path))
    assert body["error"] == {"stage": "TTS", "code": "TTS_UNAVAILABLE"}


def test_live_tts_covers_missing_clip():
    tts = WavTTS()
    body, _, _ = turn("너 이름 뭐야?", tts=tts, cache=VoiceCache())
    assert body["status"] == "SUCCEEDED"
    assert tts.calls == [("나는 도담이야!", "v1")]


def test_expired_deadline_is_still_a_failure(tmp_path):
    make(tmp_path)
    body, _, _ = turn("너 이름 뭐야?", tts=None, cache=load(tmp_path), deadline=0)
    assert body["error"]["code"] == "DEADLINE_EXCEEDED"


def test_each_turn_gets_its_own_reference(tmp_path):
    make(tmp_path)
    cache = load(tmp_path)
    refs = {
        turn("너 이름 뭐야?", tts=None, cache=cache)[0]["tts"]["audioReference"]
        for _ in range(3)
    }
    assert len(refs) == 3


def test_log_has_cache_id_but_no_utterance(tmp_path, caplog):
    make(tmp_path)
    with caplog.at_level("INFO", logger="api"):
        turn("너 이름 뭐야?", tts=None, cache=load(tmp_path))
        turn("오늘 축구했어", tts=WavTTS(), cache=load(tmp_path))
    assert "answer_cache=name" in caplog.text
    assert "answer_cache=-" in caplog.text
    assert "이름" not in caplog.text and "축구" not in caplog.text


# ---------------------------------------------------------------- 스크립트와 저장소


def test_script_without_tts_explains_and_fails(monkeypatch, capsys):
    monkeypatch.setattr(make_voice_cache, "load_dotenv", lambda: None)
    monkeypatch.setattr(make_voice_cache, "build_tts", lambda: None)
    assert make_voice_cache.main([]) == 1
    assert "api/tts_config.py" in capsys.readouterr().out


def test_script_makes_then_checks(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(make_voice_cache, "load_dotenv", lambda: None)
    monkeypatch.setattr(make_voice_cache, "build_tts", WavTTS)
    monkeypatch.setattr(make_voice_cache, "VOICE_DIR", tmp_path)
    assert make_voice_cache.main(["--check"]) == 1
    assert make_voice_cache.main([]) == 0
    assert make_voice_cache.main(["--check"]) == 0
    assert "9/9" in capsys.readouterr().out


@pytest.mark.skipif(
    not (VOICE_DIR / "manifest.json").exists(), reason="아직 음성을 만들지 않았다"
)
def test_committed_voices_match_current_lines():
    """문구나 목소리를 바꾸고 음성을 다시 만들지 않으면 실패한다."""
    tts = tts_config.build_tts()
    cache = VoiceCache.load(
        voice=tts_config.TTS_VOICE, engine=tts.name if tts else None
    )
    assert len(cache) == len(SPOKEN_LINES)
