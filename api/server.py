"""
AI 내부 API 서버 (AI_Handoff 1. 음성 대화 API, TTS 는 B안 오디오 참조 전달).

    .venv/bin/uvicorn api.server:app --port 8000

POST /internal/ai/turns   multipart/form-data
    metadata: application/json Part (requestId, conversationId, turnId, locale, child,
              previousTurns, deadline)
    audio:    audio/mp4(M4A, AAC-LC) 또는 audio/webm(Opus) Part. 바이너리 그대로.
    -> application/json 응답 (api/turn_service.py 참고).
       입력 문맥 16,000토큰 초과는 HTTP 413. 그 외 처리 결과는 HTTP 200과 body의 status로 구분한다.

GET /internal/ai/audio/{audioReference}
    -> 200 TTS 음성 / 404 참조 없음 / 410 참조 만료

GET /health
    -> 모델 로딩이 끝났는지. 인증 없음.

서버 간 인증: AI_SERVER_TOKEN 환경변수가 있으면 /internal/** 요청에
"Authorization: Bearer <토큰>" 을 요구한다. 방식은 백엔드와 확정 전 임시안.

엔진은 서버 시작 시 한 번 만든다. Qwen3-ASR 로딩에 수십 초가 걸린다.
감정 분류기는 models/model/ 의 학습 모델을 쓴다. 가중치가 없으면 규칙 기반으로 내려간다.
LLM 과 페르소나는 환경변수로 고른다 (api/llm_config.py). 비우면 SCRUM-215 에서 잰
anthropic / claude-haiku-5-5 / v2 로 뜬다. 평가하지 않은 조합이면 경고 로그를 남긴다.
필요한 환경변수: 고른 공급사의 API 키 (기본은 ANTHROPIC_API_KEY).
선택: LLM_PROVIDER, LLM_MODEL, LLM_PERSONA, QWEN_ASR_MODEL, AI_SERVER_TOKEN, EMOTION_MODEL_DIR.
TTS 엔진은 아직 없어서 응답은 FAILED(TTS_UNAVAILABLE)로 나간다. stt·reply 는 실린다.
TTS 를 연결할 때는 api/tts_config.py 를 채운다. 고정 문장의 음성은 api/voice_cache.py 참고.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from starlette.datastructures import UploadFile
from starlette.responses import JSONResponse

from api.audio_store import Lookup
from api.turn_service import StageError, TurnService, failed_response

_log = logging.getLogger(__name__)
_service: TurnService | None = None


def build_service() -> TurnService:
    mode = os.environ.get("DODAM_AI_MODE", "live")
    if mode == "mock":
        from core.fakes import FakeLLM, FakeSTT
        from safety.checkers import ReadabilityChecker, RuleChecker

        _log.warning("Mock AI 사용 중: 실제 음성 인식과 외부 LLM 호출을 생략합니다.")
        return TurnService(
            stt=FakeSTT("오늘 친구랑 놀았어!"),
            llm=FakeLLM(["재미있었겠다! 무슨 놀이를 했어?"]),
            tts=None,
            input_checkers=[RuleChecker()],
            output_checkers=[RuleChecker(), ReadabilityChecker()],
        )
    if mode != "live":
        raise ValueError("DODAM_AI_MODE must be live or mock")

    # 무거운 import 는 서버를 띄울 때만 한다.
    from api import tts_config
    from api.llm_config import build_serving_llm, ensure_api_logging
    from api.voice_cache import VoiceCache
    from context.persona import PERSONAS
    from safety.checkers import ReadabilityChecker, RuleChecker
    from stt.qwen import QwenSTT

    # STT 모델 로딩(수십 초) 전에 LLM 설정 오류를 먼저 드러낸다.
    ensure_api_logging()
    llm, persona = build_serving_llm()
    if not callable(getattr(llm, "count_input_tokens", None)):
        raise ValueError("서버용 LLM은 입력 토큰 계산을 지원해야 합니다.")
    tts = tts_config.build_tts()
    voices = VoiceCache.load(
        voice=tts_config.TTS_VOICE, engine=tts.name if tts else None
    )
    _log.info("미리 만든 음성 %d개를 쓴다", len(voices))
    return TurnService(
        stt=QwenSTT(),
        llm=llm,
        persona=PERSONAS[persona],
        tts=tts,
        tts_voice=tts_config.TTS_VOICE,
        tts_content_type=tts_config.TTS_CONTENT_TYPE,
        voice_cache=voices,
        input_checkers=[RuleChecker()],
        output_checkers=[RuleChecker(), ReadabilityChecker()],
        emotion_classifier=build_emotion_classifier(),
    )


def build_emotion_classifier():
    """학습된 감정 분류기를 올린다. 못 올리면 규칙 기반으로 내려간다.

    감정 분류는 대화를 막지 않는다는 불변식이 서버 기동에도 적용된다. 가중치를 안 받은
    개발 환경에서도 서버는 떠야 한다.
    """
    from emotion.checkers import RuleEmotionClassifier
    from emotion.model import BertEmotionClassifier

    try:
        return BertEmotionClassifier.load()
    except (FileNotFoundError, ImportError, ValueError) as exc:
        _log.warning("학습된 감정 분류기를 못 올려 규칙 기반으로 동작한다: %s", exc)
        return RuleEmotionClassifier()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service
    load_dotenv()
    if not os.environ.get("AI_SERVER_TOKEN"):
        _log.warning("AI_SERVER_TOKEN 이 없어 서버 간 인증 없이 동작한다. 개발용으로만 쓸 것.")
    _service = build_service()
    yield


app = FastAPI(
    title="DodamDodam AI (MOCK)" if os.environ.get("DODAM_AI_MODE") == "mock" else "DodamDodam AI",
    version=(Path(__file__).resolve().parents[1] / "VERSION").read_text().strip(),
    lifespan=lifespan,
)


def require_server_token(authorization: str | None = Header(default=None)) -> None:
    token = os.environ.get("AI_SERVER_TOKEN")
    if not token:
        return
    if not authorization or not hmac.compare_digest(authorization, f"Bearer {token}"):
        raise HTTPException(status_code=401)


@app.get("/health")
async def health():
    return {"ready": _service is not None}


@app.post("/internal/ai/turns", dependencies=[Depends(require_server_token)])
async def turns(request: Request):
    form = await request.form()
    raw_meta = form.get("metadata")
    audio = form.get("audio")

    # metadata 는 application/json Part 다. 클라이언트에 따라 파일 Part 로 올 수도 있다.
    if isinstance(raw_meta, UploadFile):
        raw_meta = (await raw_meta.read()).decode("utf-8", errors="replace")
    try:
        meta = json.loads(raw_meta) if raw_meta is not None else None
    except json.JSONDecodeError:
        meta = None
    if not isinstance(meta, dict):
        return failed_response(
            {}, StageError("REQUEST", "INVALID_REQUEST", "metadata part")
        )
    if not isinstance(audio, UploadFile):
        return failed_response(
            meta, StageError("REQUEST", "INVALID_REQUEST", "audio part")
        )
    if _service is None:
        return failed_response(
            meta, StageError("REQUEST", "NOT_READY", "models are still loading")
        )
    result = await _service.handle(await audio.read(), meta)
    error = result.get("error")
    if error and error["code"] == "CONTEXT_TOO_LARGE":
        return JSONResponse(status_code=413, content={"error": error})
    return result


@app.get(
    "/internal/ai/audio/{ref}", dependencies=[Depends(require_server_token)]
)
async def tts_audio(ref: str):
    if _service is None:
        raise HTTPException(status_code=503)
    status, audio, content_type = _service.audio_store.get(ref)
    if status is Lookup.EXPIRED:
        raise HTTPException(status_code=410)
    if status is Lookup.MISSING:
        raise HTTPException(status_code=404)
    return Response(content=audio, media_type=content_type)
