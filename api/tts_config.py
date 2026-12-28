"""운영 TTS 설정 (SCRUM-153). TTS 를 연결할 때 이 파일을 채운다.

1. build_tts() 가 TTSEngine 구현체를 돌려주게 하고, 목소리와 출력 형식을 맞춘다.
2. python make_voice_cache.py 로 고정 문장의 음성을 만든다.
3. assets/voice/ 에 생긴 파일을 커밋한다.

서버와 make_voice_cache.py 가 같은 값을 쓰므로 미리 만든 음성과 실시간 음성의 목소리가 같다.
"""

from __future__ import annotations

from core.interfaces import TTSEngine

TTS_VOICE = "default"
TTS_CONTENT_TYPE = "audio/wav"


def build_tts() -> TTSEngine | None:
    """운영 TTS 엔진을 만든다.

    Returns:
        TTS 엔진. 아직 연결하지 않아 None 이다.
    """
    return None
