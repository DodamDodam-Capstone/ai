FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=4s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import json,sys,urllib.request as u; sys.exit(0 if json.load(u.urlopen('http://127.0.0.1:8000/health',timeout=3)).get('ready') is True else 1)"]
CMD ["python", "-m", "uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# 런타임 파일만 복사한다. 모델 가중치와 인증 정보는 이미지에 넣지 않는다.
FROM base AS source
COPY VERSION ./
COPY api/*.py ./api/
COPY context/*.py ./context/
COPY core/*.py ./core/
COPY emotion/*.py ./emotion/
COPY safety/*.py ./safety/
COPY llm/*.py ./llm/
COPY stt/*.py ./stt/
COPY assets/voice/ ./assets/voice/

# 백엔드 연결 확인용. 실제 서버와 같은 라우트, 인증, 요청 검사와 부분 실패 응답을 사용한다.
FROM base AS mock
RUN pip install --no-cache-dir fastapi==0.142.2 uvicorn==0.54.0 python-multipart==0.0.32 "python-dotenv>=1.0" pydantic==2.13.5 && pip check
COPY --from=source /app /app
COPY docker/smoke.py ./docker/
ENV DODAM_AI_MODE=mock
USER 10001:10001

# 기본 이미지는 실제 STT와 LLM을 사용한다. GPU가 없으면 QwenSTT가 CPU를 선택한다.
FROM base AS live
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libsndfile1 sox ffmpeg ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-stt.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt -r requirements-stt.txt && pip check
# Triton은 첫 GPU 추론 때 C 컴파일러를 사용한다.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
ENV HOME=/home/ai HF_HOME=/home/ai/.cache/huggingface HF_HUB_DISABLE_TELEMETRY=1
RUN groupadd --gid 10001 ai && useradd --uid 10001 --gid 10001 --create-home ai \
    && install -d -o ai -g ai /home/ai/.cache /home/ai/.cache/huggingface
COPY --from=source /app /app
COPY models/model/*.json models/model/preprocessing.py ./models/model/
USER 10001:10001
HEALTHCHECK --interval=10s --timeout=4s --start-period=20m --retries=5 \
    CMD ["python", "-c", "import json,sys,urllib.request as u; sys.exit(0 if json.load(u.urlopen('http://127.0.0.1:8000/health',timeout=3)).get('ready') is True else 1)"]
