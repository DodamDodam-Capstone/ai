# 도담도담 AI 서버 실행

Docker와 Compose v2 이상이 있는 Linux 컨테이너 환경에서 실행한다. 명령은 AI 저장소 또는 전달받은 압축 파일을 푼 폴더의 루트 기준이다. 호스트에 Python이나 CUDA 툴킷을 별도로 설치할 필요가 없다.

## 백엔드 연결 확인

```sh
docker compose up -d --build --wait
docker compose exec -T ai python docker/smoke.py
```

기본 Compose는 `mock` 빌드 단계를 선택한다. API 키, GPU, 모델 가중치가 필요 없다. 모의 서버는 입력 오디오를 해독하지 않고 정해진 STT와 답변을 반환한다. 실제 FastAPI 요청 파싱, 인증, 식별자, 안전 검사와 TTS 미구성 처리를 확인한다. 점검 명령이 PASS를 출력하면 연결 검사가 끝난다. 이 검사는 실제 음성 인식과 모델 품질을 평가하지 않는다.

- 호스트에서 실행한 Spring Boot는 `http://127.0.0.1:8000`을 사용한다. 포트가 겹치면 루트의 로컬 `.env`에 `AI_PORT=18000`을 지정해 다시 실행한다.
- 같은 Compose 네트워크의 다른 컨테이너에서는 `http://ai:8000`을 사용한다. 다른 Compose 프로젝트는 기본 네트워크가 서로 다르다.
- `GET /health`의 기대값은 `{"ready":true}`다. `GET /openapi.json`의 제목에 `(MOCK)`이 있으면 모의 모드다.
- 로컬 전용 포트만 공개한다. 인증을 검사하려면 `.env`에서 임의의 `AI_SERVER_TOKEN`을 지정하고 같은 값을 백엔드에 전달한다. 인증이 켜지면 내부 요청에 `Authorization: Bearer <토큰>`이 필요하고 상태 확인에는 필요 없다. 로컬 외부에 인증 없이 노출하지 않는다.
- 종료는 `docker compose down`으로 한다. 서버 소스가 이미지에 포함되므로 코드를 바꾸면 `--build`로 다시 빌드한다.

## 발화 API

`POST /internal/ai/turns`로 `multipart/form-data`를 전송한다. `metadata`는 application/json, `audio`는 M4A(AAC-LC)면 audio/mp4, WebM(Opus)이면 audio/webm으로 보낸다. 예제는 `docker/smoke.py`에 있다. 같은 세션에서 conversationId를 유지하고 요청마다 requestId, turnId, 시간대 포함 deadline을 새로 만든다. previousTurns에는 전달이 허용된 기존 턴의 sequence, childText, replyText를 넣는다. AI는 양쪽 텍스트가 모두 빈 턴을 제외하고 sequence 기준 최근 3턴만 LLM에 전달한다. 현재 발화는 별도이며 전체 입력 한도는 16,000토큰이다.

현재 TTS 엔진이 없다. 일반 발화는 HTTP 200과 함께 `status=FAILED`, `error.code=TTS_UNAVAILABLE`, `tts=null`이 반환될 수 있다. 이때 stt와 reply가 있어도 음성 합성이 성공한 것으로 처리하지 않는다. 필드별 저장·표시·재사용 정책을 확인한다. 모의 응답은 정해진 예시이고 실제 운영용 성공 WAV 응답이나 세션 요약을 제공하지 않는다.

## 실제 모델

기본 Dockerfile의 최종 단계는 `live`다. `docker build -t dodam-ai:live .`로도 빌드할 수 있다. 새 환경에서는 Linux x86_64 기준 GPU 지원 라이브러리까지 포함된 대형 이미지와 Qwen 음성 모델 약 4.7GB를 내려받을 공간이 필요하다. 모델은 처음 서버를 시작할 때 다운로드되고 `hf-cache` 볼륨에 유지된다.

루트의 로컬 `.env` 파일에 `ANTHROPIC_API_KEY`를 설정한다. API 키가 없는 상태에서는 아래 설정이 실패한다. 모의 모드에는 이 키가 전달되지 않는다. `.env`는 커밋하거나 공유하지 않는다. 실제 발화는 외부 LLM으로 텍스트가 전송되고 비용이 발생할 수 있으므로 허용된 테스트 음성을 쓴다.

CPU에서 실행하려면 다음 명령을 사용한다.

```sh
docker compose -f compose.yaml -f compose.live.yaml up -d --build --wait --wait-timeout 1500
```

NVIDIA GPU를 Docker에서 사용할 수 있으면 아래 명령을 사용한다.

```sh
docker compose -f compose.yaml -f compose.live.yaml -f compose.gpu.yaml up -d --build --wait --wait-timeout 1500
```

실행한 조합으로 `up` 뒤의 옵션 대신 `logs -f ai` 또는 `down`을 사용한다. `docker compose config`는 키를 출력할 수 있어 검사에는 `config --quiet`을 쓴다. Docker 관리자에게 런타임 환경 변수가 보일 수 있다.

감정 분류기의 model.safetensors는 이미지와 배포 파일에서 제외한다. 없으면 규칙 기반 분류기로 동작한다. 학습 모델을 쓰려면 팀에서 제공하는 가중치를 models/model/에 넣고 live 명령에 `-f compose.bert.yaml`을 up 앞에 추가한다. 해당 파일만 읽기 전용으로 연결한다. 가중치 안내는 models/README.md를 참고한다.

## integration 연결

AI 저장소가 integration의 `.components/ai`에 체크아웃된 상태에서 `docker/compose.integration.yaml`을 integration 루트의 `compose.ai.yaml`로 복사한다. 아래 명령을 그 루트에서 실행한다. 이 예제는 호스트 포트를 열지 않는다. 기본적으로 키 없는 모의 AI만 빌드한다.

```sh
docker compose -f compose.ai.yaml config --quiet
docker compose -f compose.ai.yaml build --pull
docker compose -f compose.ai.yaml up -d --wait
docker compose -f compose.ai.yaml exec -T ai python docker/smoke.py
docker compose -f compose.ai.yaml down
```

기존 백엔드 서비스와 결합할 때는 같은 Compose 프로젝트에서 두 파일을 함께 지정한다. 백엔드 서비스 설정에 아래 항목을 병합한다. AI_BASE_URL과 AI_SERVER_TOKEN은 제안한 설정명이며 실제 Spring 게이트웨이가 값을 읽고 Bearer 헤더를 전송해야 한다.

```yaml
services:
  backend:
    depends_on:
      ai:
        condition: service_healthy
    environment:
      AI_BASE_URL: http://ai:8000
      AI_SERVER_TOKEN: "${AI_SERVER_TOKEN:-}"
```

integration CI는 루트의 표준 Compose 파일 이름을 탐색한다. compose.ai.yaml 예제만 복사해 두면 자동 실행되지 않는다. 먼저 Dockerfile이 포함된 AI 커밋이 main에 반영되고 components.lock.json의 ai SHA가 갱신되어야 한다. 이후 통합 루트 compose.yaml에 ai 서비스를 포함한다. 실제 모드에서는 target을 live로 바꾸고 키 전달, 모델 캐시 볼륨과 필요한 GPU 설정도 함께 적용한다.
