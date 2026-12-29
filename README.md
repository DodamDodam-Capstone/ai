# DodamDodam AI

DodamDodam 캡스톤 프로젝트의 AI 서비스 저장소입니다.

AI CI는 `.python-version`의 Python으로 프로젝트를 설치하고 `tests/`를 실행합니다.
프로젝트 설정이 없거나 실제로 실행된 테스트가 없으면 품질 검사가 실패합니다.

Organization 전체 협업 흐름은
[integration 저장소 문서](https://github.com/DodamDodam-Capstone/integration/blob/main/docs/GITHUB_WORKFLOW.md)에서
관리합니다.

AI의 Jira Epic·Task 명명과 GitHub Issue·브랜치·PR 연결 규칙은
[`docs/JIRA_WORKFLOW.md`](docs/JIRA_WORKFLOW.md)를 따릅니다.

처음 업무를 시작하는 팀원은 Jira-first와 GitHub-first 선택 기준, 실제 branch,
commit, PR 예시가 포함된
[`docs/TEAM_WORKFLOW_GUIDE.md`](docs/TEAM_WORKFLOW_GUIDE.md)를 먼저 확인합니다.

기능 변경은 작업 브랜치에서 `development`로 squash merge합니다. 검증된
`development`는 보호된 PR과 사람의 승인을 거쳐 merge commit으로 `main`에
승격합니다. `main` 대상 PR의 source branch는 `development`만 허용하며 긴급
수정도 먼저 `development`에 반영합니다. `main`의 품질 검사가 통과하면 같은 SHA에 릴리스 브랜치와 태그, GitHub Release를 만들고
`integration`의 development에 해당 SHA를 반영할 Bot PR 생성을 요청합니다.
[스프린트 릴리스 절차](docs/TEAM_WORKFLOW_GUIDE.md#스프린트-릴리스)를 따릅니다.

2026-09-03에는 기존 AI 작업을 삭제하거나 재작성하지 않고, 먼저 반영되어 있던
`main` 계보를 merge commit으로 `development`에 연결해 장기 브랜치를
정렬했습니다.

# 파이프라인

STT → 안전검사(입력) → LLM → 안전검사(출력) → TTS

## 실행

```bash
pip install -r requirements.txt
python demo.py          # API 키 없이 안전 필터 검증
python -m pytest        # 테스트
```

여기까지는 키가 필요 없습니다.
실제 벤더를 호출하려면 `.env.example` 을 `.env` 로 복사하고 값을 채웁니다.

```bash
python smoke_gemini.py  # Gemini 실측 (지연/토큰/비용/캐시)
python list_models.py   # 사용 가능한 모델 목록
```

## Docker로 백엔드 연동 검사

저장소 루트에서 실행한다. 기본 Compose는 GPU와 API 키 없이 모의 음성 인식과 고정 답변을 사용한다.

```sh
docker compose up -d --build --wait
docker compose exec -T ai python docker/smoke.py
docker compose down
```

[실제 모델 실행, 인증, integration 구성과 응답 해석](docker/README.md)을 참고한다.

## STT·AI 내부 API 서버

STT 는 Qwen3-ASR 1.7B 를 씁니다. 추가 의존성은 `requirements-stt.txt` 에 있습니다.

```bash
pip install -r requirements.txt -r requirements-stt.txt
python -m stt_eval.evaluate --set age_400   # AI-Hub 아동 음성으로 STT 정확도 평가
python -m stt_eval.be_format_check          # 백엔드 연동 형식으로 STT 검증
uvicorn api.server:app --port 8000          # 백엔드가 호출하는 AI 내부 API
```

TTS 를 연결할 때는 `api/tts_config.py` 를 채운 뒤 고정 문장의 음성을 만듭니다.
자세한 내용은 [`assets/voice/README.md`](assets/voice/README.md)에 있습니다.

```bash
python make_voice_cache.py
```

- 선정 근거·결과·재현 방법: [`docs/stt/STT_EXPERIMENTS.md`](docs/stt/STT_EXPERIMENTS.md)
- 백엔드 연동 명세: [`docs/api/AI_HANDOFF.md`](docs/api/AI_HANDOFF.md)

`.env` 로드는 진입점 스크립트의 책임입니다. 라이브러리(`llm/`, `stt/`)는 환경변수를
읽기만 하므로, 새 진입점을 만들면 `load_dotenv()` 를 직접 호출하세요.

## 테스트

```
tests/test_severity.py           severity-levels.md 종합 예시 표의 실행 가능한 사본
tests/test_safety_invariants.py  깨지면 실제 피해가 되는 항목만 모은 것
tests/test_turn_service.py       백엔드 연동 응답 형식 (docs/api/AI_HANDOFF.md 1장)
tests/test_ai_server.py          AI 내부 API 의 HTTP 계약 (fastapi 가 없으면 건너뜀)
tests/test_stt_metrics.py        STT 평가 지표 정의
tests/test_answer_cache.py       정해진 질문 답변 캐시
tests/test_fixed_phrases.py      고정 멘트 문구와 ID
tests/test_voice_cache.py        미리 만든 음성
```

# 설계 규칙
1. **오케스트레이터는 벤더 SDK를 import 하지 않는다.** 전부 인터페이스를 경유합니다.
   - STT/LLM 벤치마크가 "구현체 추가"로 끝납니다.
2. **static_system 은 절대 턴마다 바뀌지 않는다.**
3. **모든 안전 판정을 로그에 남긴다.**
