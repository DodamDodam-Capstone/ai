"""모의 컨테이너 연결 확인. 실제 모델에는 발화 요청을 보내지 않는다."""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


def check(base):
    def get(path):
        with urlopen(base + path, timeout=5) as response:
            return json.load(response)

    if get("/health").get("ready") is not True:
        raise SystemExit("AI is not ready")
    if get("/openapi.json")["info"]["title"] != "DodamDodam AI (MOCK)":
        raise SystemExit("Only the mock server may receive this probe")

    ids = {key: str(uuid4()) for key in ("requestId", "conversationId", "turnId")}
    meta = dict(
        **ids, locale="ko-KR", child={"nickname": "하늘", "interests": ["공룡"]},
        previousTurns=[], previousSummaries=[], personalizationDocument=None,
        deadline=(datetime.now(timezone.utc) + timedelta(seconds=20)).isoformat(),
    )
    boundary = uuid4().hex
    # 모의 STT는 실제 디코딩을 하지 않는다.
    data = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="metadata"\r\n'
        f'Content-Type: application/json\r\n\r\n{json.dumps(meta)}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="test.webm"\r\n'
        f'Content-Type: audio/webm\r\n\r\nmock\r\n--{boundary}--\r\n'
    ).encode()
    request = Request(base + "/internal/ai/turns", data=data, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}"
    })
    token = os.getenv("AI_SERVER_TOKEN")
    if token:
        try:
            with urlopen(request, timeout=5):
                raise SystemExit("Expected 401 without token")
        except HTTPError as exc:
            if exc.code != 401:
                raise
        request.add_header("Authorization", f"Bearer {token}")
    with urlopen(request, timeout=10) as response:
        body = json.load(response)
        if response.status != 200 or not all(body.get(k) == v for k, v in ids.items()):
            raise SystemExit("Unexpected HTTP response or identifiers")
    if (body.get("status") != "FAILED"
            or body.get("error") != {"stage": "TTS", "code": "TTS_UNAVAILABLE"}
            or not all((body.get(k) or {}).get("text") for k in ("stt", "reply"))):
        raise SystemExit("Expected text and TTS_UNAVAILABLE")
    print("PASS: mock /health, multipart /turns, IDs, STT + reply, TTS_UNAVAILABLE")


if __name__ == "__main__":
    check(sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000")
