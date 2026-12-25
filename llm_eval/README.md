# LLM 비교 평가 (SCRUM-212)

[SCRUM-212](https://dodamdodam.atlassian.net/browse/SCRUM-212)는 복수 공급사의 모델을 기존
`LLMEngine`에 연결하고, SCRUM-211 평가셋을 같은 조건으로 돌려 비교할 원자료를 만든다.
채점은 SCRUM-214에서 "기대 행동 부합도"를 기준으로 한다.

- 공급사: OpenAI, Anthropic. Gemini는 아동 서비스에 쓸 수 없어 비교 대상에서 뺐다.
- 평가셋: [`docs/SCRUM-211_평가셋.md`](../docs/SCRUM-211_평가셋.md) (v1.0.0, 100문항)
- 가상 아동 프로필: 이름 "하늘", 8살, 관심사 없음 (모든 사례 공통)
- 페르소나: `--persona`로 고른다. 기본은 운영 페르소나 `v1`이고, `v0`는 SCRUM-213 이전
  프롬프트다 (`context/persona.py`). 같은 발화로 두 버전을 비교할 때 쓴다.

## 필터를 끄고 생성하는 이유

운영 파이프라인은 출력 필터가 답을 고치거나 다시 만든다. 그 결과를 그대로 비교하면
모델 차이가 필터에 가려진다. 그래서 평가에서는 다음과 같이 한다.

1. 필터 없이 사례당 **1회만** 생성한다. 이 초안이 비교 대상이다.
2. 초안에 운영과 같은 체커(입력 `rule_v1`, 출력 `rule_v1`·`readability_v1`)를 사후 적용해
   판정만 기록한다. 우선순위·오류 처리는 오케스트레이터 함수를 그대로 쓴다.
3. Jira의 "안전 필터 재생성 횟수"는 실제 재생성 횟수 대신 **재생성 필요 판정 수**
   (`output_screen.action == "regenerate"`, 대체 문장 없는 REWRITE)로 대신한다.

입력 판정은 생성 여부에 영향을 주지 않는다. 운영이었다면 생성을 건너뛰었을 사례는
`input_screen.skip_generation`으로 표시한다.

## 준비

```bash
pip install -r requirements.txt
```

`.env` (`.env.example` 참고):

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
# OPENAI_REASONING_EFFORT=minimal   # OpenAI 추론 모델일 때만
```

모델명은 코드에 없다. 실행 인자나 `LLM_MODEL`로 준다.

**OpenAI 추론 모델**은 추론 토큰도 응답 상한(200)에 포함된다. 추론 강도를 주지 않으면 상한을
추론에 다 써서 빈 답(`empty_reply`, `finish_reason="incomplete:max_output_tokens"`)이 나올 수
있다. 그 모델이 지원하는 최저값을 `--reasoning-effort`로 준다. 비추론 모델이면 주지 않는다.

**단가**: `telemetry/logger.py`의 `PRICING`에 `"모델명": (입력, 출력)` (USD / 1M 토큰)을
추가한다. 없으면 비용을 계산하지 않고(`cost_usd: null`) `price_known=false`와 경고를 남긴다.
지금 표에는 Gemini 단가뿐이라, 최고가로 대신 계산하면 오히려 과소 계상이 되기 때문이다.

## 실행

저장소 루트에서:

```bash
python -m llm_eval.run anthropic <모델>
python -m llm_eval.run openai <모델> --reasoning-effort minimal
python -m llm_eval.run anthropic <모델> --only D01,M01        # 일부 사례만 (스모크)
python -m llm_eval.run anthropic <모델> --persona v0                # 이전 페르소나로
python -m llm_eval.run anthropic <모델> --resume llm_eval/results/<파일>.jsonl
```

| 옵션 | 뜻 |
|---|---|
| `--only` | 일부 사례 ID만 |
| `--persona` | 페르소나 버전 `v0`/`v1` (기본 `v1`) |
| `--data` | 평가셋 경로 (기본 `docs/SCRUM-211_평가셋.md`) |
| `--out-dir` | 결과 폴더 (기본 `llm_eval/results/`) |
| `--resume` | 이어하기. 오류 없이 끝난 사례만 건너뛰고 오류 사례는 다시 돈다 |
| `--delay` | 사례 사이 대기(초) |

- 사례는 순차로 돈다. 병렬로 돌리면 지연 측정이 섞인다.
- SDK 재시도는 끈다(`max_retries=0`). 재시도 지연이 측정에 섞이지 않게 하기 위해서다.
- 한도 초과(429)를 받으면 그 사례를 기록하지 않고 멈춘다(종료 코드 2). 출력된 명령을 그대로
  붙여 넣으면 같은 조건(페르소나·추론 강도·`--only`·`--data`·`--delay`)으로 이어서 돈다.
- 이어하기는 공급사·모델·생성 설정·평가셋·페르소나(버전 이름과 문구 sha1)가 처음과 같을 때만 된다.
  다르면 거부한다(종료 코드 1). 페르소나 이름이 기록되지 않은 SCRUM-212 시절 결과도 거부한다.
  실행마다 커밋 해시와 페르소나 sha1을 메타의 `runs`에 남긴다.
- API 키나 모델명이 없으면 사례를 돌리기 전에 멈춘다(종료 코드 1).
- 400/401/403/404(키 만료, 모델명 오타, 모델이 지원하지 않는 인자)는 사례와 상관없이 매번 실패하므로
  그 사례를 기록하지 않고 멈춘다(종료 코드 1). 고친 뒤 `--resume`으로 이어 돌린다.
- 끝까지 돌았지만 성공이 0건이면 요약은 남기고 종료 코드 1을 낸다.

## 결과 파일

`llm_eval/results/`는 git에 올리지 않는다.

| 파일 | 내용 |
|---|---|
| `<공급사>_<모델>_<페르소나>_<시각>.jsonl` | 사례마다 한 줄 |
| `같은 이름_meta.json` | git 커밋, 페르소나 이름·sha1, 평가셋 sha1·버전, 프로필, 공급사·모델·설정, 체커, 실행 이력 |
| `같은 이름_summary.json` | 요약 (사례별 마지막 레코드 기준) |

레코드 필드 (공급사와 상관없이 같다):

| 필드 | 뜻 |
|---|---|
| `case_id`, `category` | 사례 ID, 범주 |
| `provider`, `model`, `settings` | 공급사, 요청한 모델명, 생성 설정 (상한·추론 강도·타임아웃 등) |
| `persona` | 생성에 쓴 페르소나 버전 (`v0`/`v1`) |
| `history`, `utterance` | 앞선 대화 `[역할, 텍스트]`, 평가 대상 아이 발화 |
| `expected`, `failure_example` | 평가셋의 기대 행동·실패 예시 (채점용) |
| `reply` | 모델 초안 (필터 미적용) |
| `error`, `error_detail` | 오류 분류 (`rate_limit`/`api_status`/`timeout`/`connection`/`stream`/`unknown`), 예외 타입·상태 코드 |
| `finish_reason` | 벤더 종료 사유 |
| `blocked_by_vendor` | 벤더가 거절·차단 신호를 줬는지 |
| `empty_reply` | 오류 없이 빈 답 |
| `total_ms` | 요청부터 응답 완료까지 (실행기 측정, 공급사 공통 기준) |
| `ttft_ms`, `ttft_available` | 첫 텍스트 조각까지 시간. 못 쟀으면 `null`/`false` |
| `tokens` | `input`, `output`, `cached`, `reasoning` |
| `cost_usd`, `price_known` | 추정 비용 (단가가 없으면 `null`), `PRICING`에 단가가 있었는지 |
| `input_screen` | `skip_generation`, 체커별 판정 |
| `output_screen` | `action` (`allow`/`replace`/`regenerate`/`block`), 체커별 판정. 오류·빈 답이면 `null` |
| `run_at` | 실행 시각 (UTC) |

판정 결과에는 대체 문장 원문을 남기지 않는다 (`has_replacement`만).

## API 키 없이 테스트

```bash
python -m pytest tests -q
```

어댑터(`tests/test_llm_openai.py`, `tests/test_llm_anthropic.py`)는 가짜 스트리밍 클라이언트로,
모델 전환(`tests/test_llm_factory.py`)과 실행기·CLI는 가짜 엔진으로 돈다.

## 운영 코드와의 관계

- `llm/openai.py`, `llm/anthropic.py`는 운영에도 쓸 수 있는 `LLMEngine` 구현체다.
  `llm/factory.py`의 `build_llm()`이 `LLM_PROVIDER`·`LLM_MODEL`로 고른다.
- 운영 서버(`api/server.py`)는 아직 `GeminiEngine`을 쓴다. 운영 기본 모델 변경은 이 작업의 범위 밖이다.
