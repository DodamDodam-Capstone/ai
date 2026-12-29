"""
고정 문장의 음성을 만들어 assets/voice/ 에 저장한다 (SCRUM-153).

    python make_voice_cache.py           # 전부 새로 만든다 (TTS 호출 비용 발생)
    python make_voice_cache.py --check   # 만들지 않고 쓸 수 있는지만 확인한다

TTS 는 api/tts_config.py 의 build_tts() 를 쓴다. 문구, 목소리, TTS 엔진이 바뀌면 다시 돌린다.
"""

from __future__ import annotations

import argparse
import asyncio

from dotenv import load_dotenv

from api.tts_config import TTS_CONTENT_TYPE, TTS_VOICE, build_tts
from api.voice_cache import SPOKEN_LINES, VOICE_DIR, VoiceCache, write_voice_cache


def main(argv: list[str] | None = None) -> int:
    """음성을 만들거나, --check 면 쓸 수 있는지만 확인한다.

    Args:
        argv: 명령줄 인자. None 이면 sys.argv 를 쓴다.

    Returns:
        종료 코드. 모두 정상이면 0, 아니면 1.
    """
    parser = argparse.ArgumentParser(description="고정 문장 음성 만들기")
    parser.add_argument("--check", action="store_true", help="만들지 않고 확인만 한다")
    args = parser.parse_args(argv)

    load_dotenv()
    tts = build_tts()
    if args.check:
        cache = VoiceCache.load(
            voice=TTS_VOICE, engine=tts.name if tts else None, directory=VOICE_DIR
        )
        missing = [i for i, text in SPOKEN_LINES.items() if cache.find(text) is None]
        print(f"쓸 수 있는 음성 {len(cache)}/{len(SPOKEN_LINES)}개")
        if missing:
            print("다시 만들어야 하는 음성:", ", ".join(missing))
        return 1 if missing else 0

    if tts is None:
        print(
            "TTS 가 연결되지 않았습니다. api/tts_config.py 의 build_tts() 를 먼저 채우세요."
        )
        return 1
    made = asyncio.run(
        write_voice_cache(
            tts, voice=TTS_VOICE, content_type=TTS_CONTENT_TYPE, directory=VOICE_DIR
        )
    )
    print(f"음성 {len(made)}개를 만들었습니다: {VOICE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
