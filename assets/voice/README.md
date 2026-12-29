# 미리 만든 음성

항상 똑같이 나가는 문장 9개의 음성을 두는 곳이다. 아직 TTS가 없어 비어 있다.

TTS를 연결한 뒤 저장소 루트에서 실행한다.

```bash
python make_voice_cache.py          # 음성 만들기
python make_voice_cache.py --check  # 확인만 하기
```

생긴 음성 파일과 `manifest.json`을 함께 커밋한다. 직접 고치지 않는다.
문구, 목소리, TTS 엔진이 바뀌면 다시 만든다.
