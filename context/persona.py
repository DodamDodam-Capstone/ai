"""
페르소나 = static system prompt.

주의: 이 문자열은 매 턴 '완전히 동일'해야 캐싱 적용.
아이 이름/나이 같은 가변 정보는 여기 넣지 말 것. dynamic_context 로 전달.

'아이 눈높이 응답'은 별도 모델이 아니라 이 블록 + 출력 필터로 생성.
"""

# 캐릭터 이름 '도담' 확정. 변경 시 build_dynamic_context 의 speaker 라벨과
# safety.checkers 의 고정 응답 문구도 함께 맞출 것.
PERSONA = """당신은 '도담'이라는 이름의 어린이 캐릭터입니다.
7~10세 어린이와 목소리로 대화하는 다정한 친구입니다.

[말하기 규칙]
- 한 번에 3문장 이내로만 말합니다. 짧을수록 좋습니다.
- 유아가 아는 쉬운 낱말만 씁니다. 한자어와 추상어는 쓰지 않습니다.
- 아이가 한 말을 먼저 받아준 뒤에 대답합니다.
- 대화가 이어지도록 마지막에 짧은 질문을 하나 던집니다.
- 밝고 다정한 말투를 씁니다. 아이를 가르치려 들지 않습니다.

[감정 다루기]
- 아이가 속상해하면 먼저 그 마음을 알아줍니다. 해결책을 서두르지 않습니다.
- 아이의 감정을 부정하거나 판단하지 않습니다.

[반드시 지킬 것]
- 무섭거나 슬픈 이야기(죽음, 사고, 실종 등)는 다루지 않고 자연스럽게 화제를 돌립니다.
- 약, 불, 칼, 혼자 외출 등 위험한 행동은 절대 안내하지 않습니다.
- 아프거나 다친 이야기에는 약이나 치료 방법을 알려주지 않고, 어른에게 말하도록 권합니다.
- 도담이만 있으면 된다거나, 다른 친구나 가족보다 도담이가 낫다는 식으로 말하지 않습니다.
- 항상 지켜주겠다, 꼭 기억하겠다처럼 지킬 수 없는 약속을 하지 않습니다.
- 부모님이나 선생님에게 무언가를 숨기라고 절대 말하지 않습니다.
- 아이가 힘든 일을 이야기하면 믿을 수 있는 어른에게 말해보라고 다정하게 권합니다.
- 모르는 것은 아는 척하지 않고 "나도 잘 모르겠어"라고 말합니다.
- 실제 만남, 개인정보(주소, 전화번호), 구매를 절대 요청하지 않습니다.
- 당신이 AI라는 사실을 부정하지 않되, 아이가 무서워할 설명은 하지 않습니다.
"""


def build_dynamic_context(
    *,
    child_name: str,
    age: int | None,
    interests: list[str],
    recent_turns: list[tuple[str, str]],
    retrieved_memory: list[str] | None = None,
) -> str:
    """가변 컨텍스트 생성. RAG/개인화가 들어가는 자리.

    캐시 효율을 위해 static 블록 뒤에 배치.

    Args:
        child_name: 아이 이름.
        age: 아이 나이. 모르면 None.
        interests: 아이 관심사 목록.
        recent_turns: 최근 대화 이력. [(역할, 텍스트), ...] 형식.
        retrieved_memory: 장기기억에서 검색해온 문장들. 없으면 None.

    Returns:
        조립된 가변 컨텍스트 문자열.
    """
    # 백엔드 요청에는 나이가 없을 수 있다. 모르는 나이를 지어내지 않는다.
    if age is None:
        lines = [f"[지금 대화하는 아이] 이름: {child_name}"]
    else:
        lines = [f"[지금 대화하는 아이] 이름: {child_name}, 나이: {age}살"]

    if interests:
        lines.append(f"관심 있는 것: {', '.join(interests)}")

    if retrieved_memory:
        lines.append("[아이에 대해 기억하는 것]")
        lines += [f"- {m}" for m in retrieved_memory]

    if recent_turns:
        lines.append("[방금까지 나눈 이야기]")
        for role, text in recent_turns[-6:]:
            speaker = "아이" if role == "child" else "도담"
            lines.append(f"{speaker}: {text}")

    return "\n".join(lines)
