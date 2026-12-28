"""
정해진 질문 답변 캐시 (SCRUM-153).

답이 항상 같은 질문은 검수한 답변을 LLM 호출 없이 바로 돌려준다.

[원칙]
- 목록은 코드에 고정한다. 실행 중에 추가하지 않으므로 아동 정보가 들어올 길이 없다.
- 띄어쓰기와 문장부호를 뺀 뒤 문장 전체가 같을 때만 쓴다. 비슷한 질문은 LLM 이 답한다.
- 캐시는 앞 대화를 보지 않는다. 대화 중간에 나와도 자연스러운 답변만 둔다.
- 페르소나가 바뀌면 답변을 다시 검수한다 (tests/test_answer_cache.py 가 알려준다).

[등록하지 않는 표현]
- "이름이 뭐야", "몇 살이야": 앞 대화에 나온 다른 대상을 묻는 말일 수 있다.
- "네 이름이 뭐야": STT 가 "내 이름이 뭐야"를 이렇게 적을 수 있다.
- "너 누구야": 역할놀이 중의 대사일 수 있다.
- "좋아하는 게 뭐야": 도담이의 취향을 지어내야 한다.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class CachedAnswer:
    """검수한 질문 하나.

    Attributes:
        id: 로그와 이후 음성 파일 연결에 쓰는 식별자.
        questions: 허용 표현. 띄어쓰기와 문장부호는 비교할 때 무시한다.
        reply: 저장된 답변.
    """

    id: str
    questions: tuple[str, ...]
    reply: str


ANSWERS: tuple[CachedAnswer, ...] = (
    CachedAnswer(
        id="name",
        questions=(
            "너 이름 뭐야",
            "너 이름이 뭐야",
            "니 이름이 뭐야",
            "너는 이름이 뭐야",
        ),
        reply="나는 도담이야!",
    ),
    CachedAnswer(
        id="identity",
        questions=(
            "너 사람이야",
            "너는 사람이야",
            "너 진짜 사람이야",
            "너 로봇이야",
            "너 인공지능이야",
        ),
        reply="나는 컴퓨터 속에 있는 인공지능 친구야. 사람도 로봇도 아니야!",
    ),
    CachedAnswer(
        id="ability",
        questions=(
            "너 뭐 할 수 있어",
            "너는 뭐 할 수 있어",
            "넌 뭘 할 수 있어",
        ),
        reply=(
            "나는 너랑 이야기할 수 있어. "
            "네 이야기도 듣고, 궁금한 것도 같이 생각해 볼 수 있어."
        ),
    ),
    CachedAnswer(
        id="age",
        questions=("너 몇 살이야", "너는 몇 살이야", "넌 몇 살이야"),
        reply="나는 인공지능이라서 나이가 없어.",
    ),
)

_IGNORED = re.compile(r"[\W_]+")


def normalize(text: str) -> str:
    """띄어쓰기와 문장부호를 뺀다. 한글 자모가 풀려 있으면 합친다.

    Args:
        text: 원래 문장.

    Returns:
        비교에 쓰는 문장.
    """
    return _IGNORED.sub("", unicodedata.normalize("NFC", text))


_BY_QUESTION = {normalize(q): a for a in ANSWERS for q in a.questions}


def find_answer(child_text: str) -> CachedAnswer | None:
    """등록된 표현과 문장 전체가 같은 저장된 답변을 찾는다.

    Args:
        child_text: STT 가 받아쓴 아이의 말.

    Returns:
        저장된 답변. 등록된 표현이 아니면 None.
    """
    return _BY_QUESTION.get(normalize(child_text))
