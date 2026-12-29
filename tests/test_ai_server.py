"""AI 내부 API 의 HTTP 계약: Part 이름, 엔드포인트, 404/410, 서버 간 인증.

fastapi 가 requirements.txt 에 없는 환경(CI)에서는 건너뛴다.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

import api.server as server  # noqa: E402
from api.turn_service import TurnService  # noqa: E402
from core.fakes import FakeLLM, FakeSTT, FakeTTS  # noqa: E402
from safety.checkers import RuleChecker  # noqa: E402

META = {
    "requestId": "request-001",
    "conversationId": "conversation-001",
    "turnId": "turn-001",
    "locale": "ko-KR",
    "child": {"nickname": "도담", "interests": []},
    "previousTurns": [],
    "deadline": "2099-01-01T00:00:00+09:00",
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("AI_SERVER_TOKEN", raising=False)
    monkeypatch.setattr(server, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        server,
        "build_service",
        lambda: TurnService(
            stt=FakeSTT("오늘 친구랑 놀았어!"),
            llm=FakeLLM(["정말 재미있었겠다!"]),
            tts=FakeTTS(),
            input_checkers=[RuleChecker()],
            output_checkers=[RuleChecker()],
        ),
    )
    with TestClient(server.app) as c:
        yield c


def post_turn(client, headers=None):
    # 백엔드(Spring)처럼 metadata 를 application/json Part 로 보낸다.
    return client.post(
        "/internal/ai/turns",
        files={
            "metadata": (None, json.dumps(META), "application/json"),
            "audio": ("audio.webm", b"<webm>", "audio/webm"),
        },
        headers=headers or {},
    )


def test_turn_and_audio_download(client):
    r = post_turn(client)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "SUCCEEDED"
    assert body["conversationId"] == "conversation-001"

    audio = client.get(f"/internal/ai/audio/{body['tts']['audioReference']}")
    assert audio.status_code == 200
    assert audio.headers["content-type"] == "audio/wav"


@pytest.mark.parametrize("tokens", [15999, 16000, 16001])
def test_session_budget(client, monkeypatch, tokens):
    from unittest.mock import AsyncMock

    engine = server._service.llm
    count = AsyncMock(return_value=tokens)
    monkeypatch.setattr(engine, "count_input_tokens", count, raising=False)
    response = post_turn(client)
    count.assert_awaited_once()
    assert count.call_args.kwargs["user_utterance"] == "오늘 친구랑 놀았어!"
    assert count.call_args.kwargs["static_system"] == server._service.persona
    if tokens <= 16000:
        assert response.status_code == 200
        assert response.json()["status"] == "SUCCEEDED"
        assert engine.calls == 1
    else:
        assert response.status_code == 413
        assert response.json() == {"error": {"stage": "REQUEST", "code": "CONTEXT_TOO_LARGE"}}
        assert engine.calls == 0


def test_token_count_failure_stops_generation(client, monkeypatch):
    from unittest.mock import AsyncMock

    engine = server._service.llm
    count = AsyncMock(side_effect=RuntimeError("unavailable"))
    monkeypatch.setattr(engine, "count_input_tokens", count, raising=False)
    body = post_turn(client).json()
    assert body["error"] == {"stage": "LLM", "code": "GENERATION_FAILED"}
    assert engine.calls == 0


def test_unknown_audio_is_404(client):
    assert client.get("/internal/ai/audio/audio-unknown").status_code == 404


def test_missing_metadata_part(client):
    r = client.post(
        "/internal/ai/turns", files={"audio": ("a.webm", b"x", "audio/webm")}
    )
    assert r.json()["error"] == {"stage": "REQUEST", "code": "INVALID_REQUEST"}


def test_server_token_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("AI_SERVER_TOKEN", "secret")

    assert post_turn(client).status_code == 401
    assert post_turn(client, {"Authorization": "Bearer wrong"}).status_code == 401
    assert post_turn(client, {"Authorization": "Bearer secret"}).status_code == 200


def test_keyless_mock_uses_real_route_and_reports_missing_tts(monkeypatch):
    monkeypatch.setenv("DODAM_AI_MODE", "mock")
    monkeypatch.setattr(server, "load_dotenv", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("AI_SERVER_TOKEN", "test-token")
    with TestClient(server.app) as client:
        assert client.get("/health").json() == {"ready": True}
        assert post_turn(client).status_code == 401
        result = post_turn(client, {"Authorization": "Bearer test-token"}).json()
        assert result["turnId"] == META["turnId"]
        assert result["stt"]["text"] and result["reply"]["text"]
        assert result["error"] == {"stage": "TTS", "code": "TTS_UNAVAILABLE"}


def test_unknown_server_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("DODAM_AI_MODE", "invalid")
    with pytest.raises(ValueError, match="DODAM_AI_MODE"):
        server.build_service()


def test_build_service_uses_serving_llm_and_persona(monkeypatch):
    # SCRUM-215: 운영 조립이 기본 조합(haiku · v2)과 주입 페르소나를 쓰는지. 무거운 STT 는 가짜로.
    import stt.qwen

    from context.persona import PERSONAS
    from llm.anthropic import AnthropicEngine

    for k in ("LLM_PROVIDER", "LLM_MODEL", "LLM_PERSONA", "ANTHROPIC_THINKING", "ANTHROPIC_EFFORT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    monkeypatch.setattr(stt.qwen, "QwenSTT", lambda: FakeSTT(""))
    monkeypatch.setattr(server, "build_emotion_classifier", lambda: None)

    service = server.build_service()

    assert isinstance(service.llm, AnthropicEngine)
    assert service.llm.model == "claude-haiku-5-5"
    assert service.persona is PERSONAS["v2"]


def test_build_service_stops_on_unknown_persona(monkeypatch):
    import stt.qwen

    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    monkeypatch.setenv("LLM_PERSONA", "v9")
    loaded = []
    monkeypatch.setattr(stt.qwen, "QwenSTT", lambda: loaded.append(1))

    with pytest.raises(ValueError, match="v9"):
        server.build_service()
    assert loaded == []  # STT 모델을 올리기 전에 멈춘다


def test_build_service_wires_tts_and_voice_cache(monkeypatch, tmp_path):
    # SCRUM-153: tts_config 만 채우고 음성을 만들면 서버가 둘 다 쓰는지.
    import asyncio

    import stt.qwen
    from api import tts_config, voice_cache

    class Tts(FakeTTS):
        name = "t"

        async def synthesize(self, text, *, voice):
            return b"RIFF\0\0\0\0WAVE" + text.encode()

    asyncio.run(
        voice_cache.write_voice_cache(
            Tts(), voice="child", content_type="audio/wav", directory=tmp_path
        )
    )
    load = voice_cache.VoiceCache.load
    monkeypatch.setattr(
        voice_cache.VoiceCache,
        "load",
        lambda **kw: load(**kw, directory=tmp_path),
    )
    monkeypatch.setattr(tts_config, "build_tts", Tts)
    monkeypatch.setattr(tts_config, "TTS_VOICE", "child")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    for name in ("DODAM_AI_MODE", "LLM_PROVIDER", "LLM_MODEL", "LLM_PERSONA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(stt.qwen, "QwenSTT", lambda: FakeSTT("너 이름 뭐야?"))
    monkeypatch.setattr(server, "build_emotion_classifier", lambda: None)

    service = server.build_service()

    assert isinstance(service.tts, Tts)
    assert service.tts_voice == "child"
    assert len(service.voice_cache) == 9
