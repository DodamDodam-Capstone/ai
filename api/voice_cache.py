"""
미리 만든 음성 (SCRUM-153).

항상 똑같이 나가는 문장(고정 멘트, 정해진 질문의 답변)은 음성을 미리 만들어
assets/voice/ 에 두고, TTS 호출 없이 바로 내보낸다.

    assets/voice/manifest.json   만든 엔진·목소리·형식과 문장별 파일
    assets/voice/<ID>.wav        ID 는 core/fixed_phrases.py, context/answer_cache.py 와 같다

문구·목소리·엔진이 manifest 와 다르면 그 음성은 쓰지 않는다. 옛 문구나 다른 목소리가
나가지 않게 하려는 것이다. 못 쓰는 음성은 실시간 TTS 가 대신하므로 서버는 그대로 뜬다.

문장이 정확히 같을 때만 찾는다. 아이마다 다른 LLM 답변은 저장하지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from context.answer_cache import ANSWERS
from core.fixed_phrases import FIXED_PHRASES
from core.interfaces import TTSEngine

_log = logging.getLogger(__name__)

VOICE_DIR = Path(__file__).resolve().parents[1] / "assets" / "voice"
MANIFEST = "manifest.json"
_EXTENSIONS = {
    "audio/wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "audio/webm": ".webm",
}

# 음성을 미리 만들 문장. {ID: 문장}
SPOKEN_LINES: dict[str, str] = {**FIXED_PHRASES, **{a.id: a.reply for a in ANSWERS}}


@dataclass(frozen=True)
class VoiceClip:
    """미리 만든 음성 하나."""

    id: str
    audio: bytes
    content_type: str


class VoiceCache:
    """서버가 켜질 때 한 번 읽어 메모리에 들고 있는다."""

    def __init__(self, clips: dict[str, VoiceClip] | None = None):
        """읽어 둔 음성으로 캐시를 만든다.

        Args:
            clips: {문장: 음성}.
        """
        self._clips = dict(clips or {})

    def __len__(self) -> int:
        return len(self._clips)

    def find(self, text: str) -> VoiceClip | None:
        """문장이 정확히 같은 음성을 찾는다.

        Args:
            text: 아이에게 내보낼 문장.

        Returns:
            미리 만든 음성. 없으면 None.
        """
        return self._clips.get(text)

    @classmethod
    def load(
        cls, *, voice: str, engine: str | None = None, directory: Path = VOICE_DIR
    ) -> VoiceCache:
        """미리 만든 음성을 읽는다. 문제가 있는 음성은 빼고, 예외는 내지 않는다.

        Args:
            voice: 지금 쓰는 목소리. 다른 목소리로 만든 음성은 모두 버린다.
            engine: 지금 쓰는 TTS 엔진 이름. None 이면(TTS 미구성) 확인하지 않는다.
            directory: 음성 폴더.

        Returns:
            쓸 수 있는 음성만 담은 캐시. 하나도 없으면 빈 캐시.
        """
        path = directory / MANIFEST
        if not path.exists():
            return cls()
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest["voice"] != voice or engine not in (None, manifest["engine"]):
                _log.warning("미리 만든 음성의 엔진이나 목소리가 달라 쓰지 않는다.")
                return cls()
            content_type = manifest["contentType"]
            entries = manifest["clips"]
            clips = {}
            for clip_id, text in SPOKEN_LINES.items():
                audio = _read_clip(directory, entries.get(clip_id), text)
                if audio is None:
                    _log.warning("미리 만든 음성을 쓸 수 없다: %s", clip_id)
                    continue
                clips[text] = VoiceClip(clip_id, audio, content_type)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            _log.warning("미리 만든 음성을 읽지 못했다: %s", type(exc).__name__)
            return cls()
        return cls(clips)


def _read_clip(directory: Path, entry: dict | None, text: str) -> bytes | None:
    """음성 하나. 없거나, 문구가 바뀌었거나, 파일이 손상됐으면 None."""
    if not entry or entry["text"] != text:
        return None
    path = directory / entry["file"]
    if not path.is_file():
        return None
    audio = path.read_bytes()
    if not audio or hashlib.sha256(audio).hexdigest() != entry["sha256"]:
        return None
    return audio


async def write_voice_cache(
    tts: TTSEngine, *, voice: str, content_type: str, directory: Path = VOICE_DIR
) -> list[str]:
    """SPOKEN_LINES 의 음성을 만들어 저장한다.

    전부 만든 뒤에 쓴다. 도중에 실패하면 기존 파일은 그대로 남는다.

    Args:
        tts: 음성을 만들 TTS 엔진.
        voice: 목소리 이름.
        content_type: 출력 형식. 예: "audio/wav".
        directory: 저장할 폴더.

    Returns:
        만든 음성의 ID 목록.

    Raises:
        ValueError: 지원하지 않는 형식이거나, 빈 음성 또는 형식이 다른 음성이 나왔을 때.
    """
    if content_type not in _EXTENSIONS:
        raise ValueError(f"지원하지 않는 음성 형식입니다: {content_type}")
    audios = {}
    for clip_id, text in SPOKEN_LINES.items():
        audio = await tts.synthesize(text, voice=voice)
        if not audio:
            raise ValueError(f"빈 음성이 나왔습니다: {clip_id}")
        if content_type == "audio/wav" and not (
            audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"
        ):
            raise ValueError(f"WAV 가 아닌 음성이 나왔습니다: {clip_id}")
        audios[clip_id] = audio

    directory.mkdir(parents=True, exist_ok=True)
    clips = {}
    for clip_id, audio in audios.items():
        name = clip_id + _EXTENSIONS[content_type]
        (directory / name).write_bytes(audio)
        clips[clip_id] = {
            "file": name,
            "text": SPOKEN_LINES[clip_id],
            "sha256": hashlib.sha256(audio).hexdigest(),
        }
    manifest = {
        "engine": tts.name,
        "voice": voice,
        "contentType": content_type,
        "clips": clips,
    }
    (directory / MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return list(clips)
