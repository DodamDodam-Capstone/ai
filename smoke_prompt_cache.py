"""
Claude 프롬프트 캐싱 실측 (SCRUM-153).

    python smoke_prompt_cache.py --runs 5

운영 기본 모델과 페르소나로 캐싱을 끈 호출과 켠 호출을 번갈아 --runs 번씩 한다.
토큰 수와 응답 시간을 비교해 ANTHROPIC_PROMPT_CACHE=1 을 켤지 정한다.
필요한 환경변수: ANTHROPIC_API_KEY. 호출 비용이 든다. 가짜 아이 정보만 보낸다.
오류나 호출 한도에 걸리면 재시도하지 않고 멈춘다.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics

from dotenv import load_dotenv

from context.persona import PERSONAS, build_dynamic_context, resolve_persona
from context.personalization import build_prompt_block
from llm.factory import build_llm

UTTERANCES = (
    "오늘 급식에 떡볶이 나왔어",
    "내일은 그림 그릴 거야",
    "나 줄넘기 열 번 했어",
)


async def measure(runs: int) -> int:
    """캐싱을 끈 호출과 켠 호출을 번갈아 재고 결과를 출력한다.

    Args:
        runs: 끈 쪽과 켠 쪽을 각각 호출할 횟수.

    Returns:
        종료 코드. 끝까지 쟀으면 0, 오류로 멈췄으면 1.
    """
    persona = PERSONAS[resolve_persona()]
    context = build_dynamic_context(
        prompt_block=build_prompt_block(
            {"child": {"nickname": "하늘이", "interests": ["공룡", "그림"]}}
        ),
        recent_turns=[("child", "안녕"), ("assistant", "안녕! 오늘은 뭐 했어?")],
    )
    engines = {
        on: build_llm("anthropic", prompt_cache=on, max_retries=0)
        for on in (False, True)
    }
    rows: dict[bool, list] = {False: [], True: []}
    for i in range(runs):
        for on, engine in engines.items():
            r = await engine.generate(
                static_system=persona,
                dynamic_context=context,
                user_utterance=UTTERANCES[i % len(UTTERANCES)],
            )
            if r.error:
                print(f"멈춤: {r.error} (성공 {len(rows[False]) + len(rows[True])}회)")
                return 1
            rows[on].append(r)
            print(
                f"캐싱 {'켬' if on else '끔'} {i + 1}회: 입력 {r.input_tokens} "
                f"읽음 {r.raw['cached_tokens']} 저장 {r.raw.get('cache_write_tokens', 0)} "
                f"첫 토큰 {r.raw['ttft_ms'] or 0:.0f}ms 전체 {r.raw['latency_ms']:.0f}ms"
            )
    for on, results in rows.items():
        # 켠 쪽의 첫 호출은 캐시를 만드는 호출이라 뺀다.
        used = results[1:] if on else results
        if used:
            print(
                f"캐싱 {'켬' if on else '끔'} 중앙값 (n={len(used)}): "
                f"첫 토큰 {statistics.median(r.raw['ttft_ms'] or 0 for r in used):.0f}ms, "
                f"전체 {statistics.median(r.raw['latency_ms'] for r in used):.0f}ms"
            )
    return 0


def main() -> int:
    """명령줄 인자를 읽어 측정을 실행한다.

    Returns:
        measure() 의 종료 코드.
    """
    parser = argparse.ArgumentParser(description="Claude 프롬프트 캐싱 실측")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    load_dotenv()
    return asyncio.run(measure(args.runs))


if __name__ == "__main__":
    raise SystemExit(main())
