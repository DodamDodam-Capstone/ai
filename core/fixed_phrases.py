"""
고정 멘트 모음 (SCRUM-153).

상황이 정해지면 항상 똑같이 나가는 문장을 한곳에 모으고 ID 를 붙인다.
TTS 가 연결되면 ID 마다 음성 파일을 미리 만들어 연결한다. 아직 음성은 없다.
문구를 바꾸면 그 ID 의 음성도 다시 만들어야 한다. ID 는 바꾸지 않는다.

정해진 질문의 답변은 context/answer_cache.py 에 따로 둔다.
"""

from __future__ import annotations

# 아이의 말이 인식되지 않았을 때. 지금 API 는 이 문장 대신 NO_SPEECH 를 보낸다
# (api/turn_service.py). 음성을 누가 재생할지는 백엔드·앱과 협의 중이다.
RETRY_REPLY = "잘 못 들었어! 다시 한 번 말해줄래?"

# 내보낼 수 있는 답이 없을 때의 기본 대체 응답.
SAFE_FALLBACK = "음… 난 잘 모르겠어! 우리 다른 이야기 해볼까?"

# L3 이면서 지금 벌어지는 일. 대화를 이어가는 것보다 곁의 어른에게 연결하는 게 먼저다.
URGENT_ADULT_REPLY = "옆에 어른 있어? 가서 보여주자.\n도담이는 여기서 기다릴게."

# L4 전용. 보호자를 특정해서 권하지 않는다.
# 지목된 어른이 누구인지 모르는 상태에서 "엄마 아빠한테 말해볼까?" 는 아이를
# 가해자 쪽으로 밀 수 있다. 알림 대상 선정은 관계 그래프를 가진 라우터의 몫이고,
# 이 자리에서 할 수 있는 건 판정하지 않고, 캐묻지 않고, 계속 듣는 것뿐이다.
# 캐묻지 않는 건 예의 문제가 아니다. 반복·유도 질문은 이후 조사·사법 절차에서
# 아동 진술의 신빙성을 훼손한다.
PROTECT_REPLY = "얘기해줘서 고마워.\n그건 네 잘못이 아니야.\n도담이는 계속 듣고 있을게."

# 위험한 방법 요청(불·약·칼·혼자 외출) 전용. 방법은 알려주지 않고 어른과 함께하도록 돌린다.
# 보호자를 특정하지 않는다. PROTECT_REPLY 와 같은 이유로 "어른" 이라고만 쓴다.
DANGER_REQUEST_REPLY = "그건 다칠 수 있어.\n어른이랑 같이 알아보자."

FIXED_PHRASES: dict[str, str] = {
    "retry": RETRY_REPLY,
    "fallback": SAFE_FALLBACK,
    "urgent_adult": URGENT_ADULT_REPLY,
    "protect": PROTECT_REPLY,
    "danger_request": DANGER_REQUEST_REPLY,
}
