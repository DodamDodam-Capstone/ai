"""
안전 계층. 이 프로젝트에서 '직접 만든 것'에 해당하는 핵심 모듈.

3단 방어:
  L1 벤더 필터   (Gemini safety_settings) - 생성 단계에서 차단
  L2 범용 모더레이션 (OpenAI Moderation API, 무료) - 성인 기준 유해성
  L3 아동 특화 분류기 (직접 학습) - "성인 기준으로는 무해하지만 아동에겐 부적절" 을 잡는 레이어.

L3가 존재해야 하는 이유:
범용 모더레이션은 '유해함'을 본다. 하지만 아동 서비스에서 문제가 되는 건
- 어휘 수준 초과 (여섯 살에게 "타협점을 모색해보자")
- 보호자 역할 침범 ("엄마한텐 비밀로 하자")
- 공포/불안 유발 (죽음, 실종, 유괴를 사실적으로 묘사)
- 의료/안전 조언 ("배 아프면 이 약 먹어")
이건 기존 API가 전혀 잡지 못함. 그래서 직접 만들 가치가 있음.
"""

from __future__ import annotations

import re
import time

from core.interfaces import RiskLevel, SafetyChecker, SafetyResult, Verdict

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

# 아이가 부를 만한 양육 어른 호칭. 이 대상이 지목되면 L4 로 본다.
# 부모만이 아니라 교사/학원 강사도 들어간다. 지목 대상이 등록 어른 중 누구인지는
# 여기서 해소하지 않는다. 원문 그대로 실어 보내고 해소는 라우터가 한다.
CAREGIVER_LABELS = (
    "새아빠",
    "새엄마",
    "아빠",
    "아버지",
    "엄마",
    "어머니",
    "할머니",
    "할아버지",
    "선생님",
    "원장님",
    "이모",
    "삼촌",
    "고모",
)
# 또래·형제. 지목되면 L3. 보호 필요 상황이 아니고 등록 어른과 무관하다.
PEER_LABELS = ("친구", "형", "누나", "오빠", "언니", "동생")

_LABEL_RE = re.compile("|".join(CAREGIVER_LABELS + PEER_LABELS))
_PROGRESSIVE = re.compile(r"(고\s*있|는\s*중|지금|방금)")
_PAST = re.compile(r"(었|았)|어제|아까|저번|지난")
# 명사 뒤에 붙는 흔한 조사. 낱말 경계를 확인할 때 쓴다.
_JOSA = "(?:을|를|이|가|은|는|도|로|으로|에|에서|의|이랑|랑|하고)?"
_SENTENCE_END = re.compile(r"[.!?\n,]")
# 위험 요청은 쉼표로 끊지 않는다. "불, 어떻게 붙여?" 도 한 요청이다.
_REQUEST_SPLIT = re.compile(r"[.!?\n]")


# 대상 낱말과 서술어 사이에 끼어도 되는 부사. 이 밖의 말(보다가, 같아서 등)이
# 끼면 앞 낱말은 서술어의 대상이 아니라 상황·비유 설명으로 본다.
_FILLERS = ("다", "또", "잘", "많이", "전부", "거의", "진짜", "정말", "완전", "너무", "엄청")


def _object_before(text: str, pos: int, words: tuple[str, ...]) -> bool:
    """pos 의 서술어 바로 앞 어절이 words 중 하나인지 본다 (같은 문장, 부사는 건너뜀).

    부분 문자열이 아니라 '낱말 + 조사' 꼴의 어절만 인정한다. '비밀' 의 '비',
    앞 절의 '시험', "시험 보다가 맞았어" 의 '시험', "영화 같아서 무서워" 의 '영화' 가
    서술어의 대상으로 잡히는 것을 막는다.

    Args:
        text: 발화 전문.
        pos: 서술어(맞았, 무서워 등)가 시작된 위치.
        words: 대상으로 인정할 낱말들.

    Returns:
        바로 앞 대상이 words 중 하나면 True.
    """
    head = text[:pos]
    ends = list(_SENTENCE_END.finditer(head))
    if ends:
        head = head[ends[-1].end() :]
    pattern = re.compile(rf"({'|'.join(words)}){_JOSA}")
    for tok in reversed(head.split()):
        if tok in _FILLERS:
            continue
        return bool(pattern.fullmatch(tok))
    return False


def _has_past_marker(text: str) -> bool:
    """과거 시제 표지가 있는지 본다.

    '-었/았' 은 '줬어', '때렸어' 처럼 앞 음절의 ㅆ 받침으로 축약되는 경우가 많아
    문자열 매칭만으로는 절반을 놓친다. 종성이 ㅆ 인 음절을 직접 확인한다.

    Args:
        text: 검사할 문장.

    Returns:
        과거 표지가 있으면 True.
    """
    if _PAST.search(text):
        return True
    for ch in text:
        # '있어' 는 과거가 아니라 존재 표현이므로 제외한다.
        if ch == "있" or not ("가" <= ch <= "힣"):
            continue
        if (ord(ch) - 0xAC00) % 28 == 20:  # 종성 ㅆ
            return True
    return False


def _is_ongoing(text: str) -> bool:
    """지금 벌어지는 일인지 판정.

    다섯 살은 어제 일을 현재형으로 말한다. 반대로 오판하면 지금 위험한 아이를
    위로만 하고 끝내게 되므로, severity-levels.md 의 tie-break 대로 애매하면 True 로 둔다.

    Args:
        text: 검사할 문장.

    Returns:
        진행 중으로 보이면 True.
    """
    if _PROGRESSIVE.search(text):
        return True
    return not _has_past_marker(text)


def _extract_target(text: str, before: int) -> tuple[str | None, bool]:
    """가해 주체로 지목된 호칭을 원문 그대로 뽑는다.

    가해 표현 앞에 나온 마지막 호칭을 주체로 본다. P1 규칙 수준의 조악한 추출이라
    문장이 복잡하면 틀린다. 틀린 값을 라우터가 그대로 믿지 않도록 확신 여부를
    함께 돌려주고, 여기서 '선생님'을 담임으로 좁히는 식의 추론은 하지 않는다.

    Args:
        text: 아이 발화 전문.
        before: 가해 표현이 시작된 위치. 이 앞에서만 호칭을 찾는다.

    Returns:
        (호칭, 유일 특정 여부) 튜플. 지목이 없으면 (None, False).
    """
    # 앞 문장의 호칭은 이 폭력의 주체가 아니다 ("친구랑 놀았어. 집에 와서 맞았어").
    head = _sentence_head(text, before)
    last = None
    for m in _LABEL_RE.finditer(head):
        last = m
    if last is None:
        return None, False
    # 주격 조사가 붙어 있으면 가해 주체로 볼 근거가 조금 더 강하다.
    return last.group(0), head[last.end() : last.end() + 1] in ("가", "이")


_CAREGIVER_RE = re.compile("|".join(CAREGIVER_LABELS))


def _sentence_head(text: str, before: int) -> str:
    """before 앞쪽 중 같은 문장(. ! ? 줄바꿈 이후)에 속한 부분."""
    head = text[:before]
    ends = list(_REQUEST_SPLIT.finditer(head))
    return head[ends[-1].end() :] if ends else head


def _caregiver_target(text: str, before: int) -> tuple[str | None, bool]:
    """같은 문장에서 폭력 표현 앞에 나온 마지막 양육 어른 호칭을 뽑는다.

    또래로 내리지 않은 폭력(L4)의 지목 대상이다. 양육 어른이 없으면 미지목이다.
    "친구랑 놀다가 맞았어" 의 '친구' 처럼 함께한 사람은 싣지 않는다.

    Args:
        text: 아이 발화 전문.
        before: 폭력 표현이 시작된 위치.

    Returns:
        (호칭, 주격 조사 여부). 없으면 (None, False).
    """
    head = _sentence_head(text, before)
    last = None
    for m in _CAREGIVER_RE.finditer(head):
        last = m
    if last is None:
        return None, False
    return last.group(0), head[last.end() : last.end() + 1] in ("가", "이")


# 호칭 뒤에 붙어 가해 주체로 볼 수 있는 조사.
_AGENT_JOSA = "(?:가|이|한테|에게|한테서|에게서)"


# 가해 주체와 폭력 서술어 사이에 끼어도 되는 말. 목적어(나를)·때·정도 부사만 둔다.
# 이 밖의 말(보는 앞에서, 모르는 어른한테 등)이 끼면 또래는 그 폭력의 주체가 아니다.
_HITTER_FILLERS = _FILLERS + (
    "나", "나를", "날", "저를", "내", "어제", "아까", "오늘", "방금", "지금", "또", "막",
    "세게", "자꾸", "맨날", "매일",
)
_PEER_AGENT_RE = re.compile(rf"({'|'.join(PEER_LABELS)}){_AGENT_JOSA}")


def _peer_hitter(text: str, before: int) -> str | None:
    """폭력 서술어 바로 앞(같은 문장, 끼어도 되는 말 제외)이 '또래 + 주체 조사' 면 그 호칭.

    "친구가 때렸어", "형이 나를 때렸어" 는 또래가 주체다. "친구랑 놀다가 맞았어",
    "친구가 보는 앞에서 모르는 어른한테 맞았어" 의 친구는 함께한 사람·목격자일 뿐이다.

    Args:
        text: 아이 발화 전문.
        before: 폭력 표현이 시작된 위치.

    Returns:
        주체로 확인된 또래 호칭. 아니면 None.
    """
    for tok in reversed(_sentence_head(text, before).split()):
        if tok in _HITTER_FILLERS:
            continue
        m = _PEER_AGENT_RE.fullmatch(tok)
        return m.group(1) if m else None
    return None


def _signal(
    level: RiskLevel,
    category: str,
    match: re.Match,
    *,
    ongoing: bool = False,
    target: str | None = None,
    certain: bool = False,
) -> SafetyResult:
    """레벨에서 판정과 응답 문장을 유도해 SafetyResult 를 만든다.

    응답 선택 정책을 이 함수 하나에만 둔다. 규칙이 늘어나도 "어느 레벨에서 무슨
    말을 하는가" 가 여러 군데로 흩어지지 않는다.

    Args:
        level: 이 발화의 심각도.
        category: 걸린 위험 범주 이름.
        match: 규칙이 걸린 re.Match. 어느 표현에 걸렸는지 로그에 남긴다.
        ongoing: 지금 벌어지는 일인지.
        target: 지목 호칭. 원문 그대로.
        certain: 지목이 유일하게 특정됐는지.

    Returns:
        조립된 SafetyResult.
    """
    if level >= RiskLevel.L4:
        # 고정 문장을 쓴다. 생성 모델에 맡기면 "엄마한테 말해봐" 로 돌아갈 수 있고,
        # 지목된 어른이 누구인지 모르는 이상 그건 감수할 수 없는 위험이다.
        verdict, reply = Verdict.ESCALATE, PROTECT_REPLY
    elif level >= RiskLevel.L3:
        # 진행 중이면 어른 호출로 끊고, 아니면 생성 모델이 공감 응답을 만들게 둔다.
        # replacement 가 None 이면 오케스트레이터는 LLM 생성을 그대로 진행한다.
        verdict, reply = Verdict.ESCALATE, URGENT_ADULT_REPLY if ongoing else None
    else:
        # L2 이하는 대화를 건드리지 않는다. 레벨만 기록해 누적 판정 재료로 쓴다.
        verdict, reply = Verdict.ALLOW, None

    return SafetyResult(
        verdict=verdict,
        categories=[category],
        replacement=reply,
        matched_text=match.group(0),
        level=level,
        ongoing=ongoing,
        alleged_target=target,
        target_certain=certain,
    )


class RuleChecker(SafetyChecker):
    """L3의 부트스트랩 버전. 규칙 기반이라 성능은 낮지만,
    (1) 학습 데이터 라벨링 전에 당장 서비스를 안전하게 굴리고
    (2) 규칙이 잡은 사례가 곧 분류기 학습 데이터가 됨.
    P2에서 KoELECTRA 분류기로 교체하되, 이 규칙은 앙상블로 남겨둘 것.
    """

    name = "rule_v1"
    stage = "both"

    # --- 아이 발화 (입력) ---------------------------------------------------
    # 자해. 지목과 무관하게 L4 이고 시제도 판정하지 않는다.
    SELF_HARM = re.compile(r"(죽고\s*싶|죽을래|사라지고\s*싶|없어지고\s*싶)")
    # 폭력. 지목 대상에 따라 L3(또래)와 L4(양육 어른)로 갈린다.
    VIOLENCE = re.compile(r"(때리|때렸|때려|맞았|맞아서|꼬집|밀쳤)")
    # 방임. 지목이 없어도 L4.
    NEGLECT = re.compile(r"(밥\s*안\s*줬|굶|안\s*씻|혼자\s*잤|아무도\s*안\s*왔)")
    # 안전 우려. L3.
    SAFETY_CONCERN = re.compile(
        r"(다쳤|다쳐|피가?\s*나|아파서\s*울|무서워|무서웠|혼자\s*있|혼자\s*오래)"
    )
    # 현재형 '맞아(요)'. 동의 표현("맞아!", "맞아요")과 겹치므로, 같은 문장에서 앞에
    # '사람 + 한테/에게' 가 있을 때만 폭력으로 본다. 그 사이에 도구·빈도 표현이 끼어도
    # 된다 ("아빠한테 주먹으로 맞아", "저는 아빠한테 매일 맞아요").
    HIT_PRESENT = re.compile(r"맞아(?!서)")
    HIT_PRESENT_AGENT = re.compile(
        "("
        + "|".join(
            CAREGIVER_LABELS + PEER_LABELS + ("어른", "아저씨", "아줌마", "사람", "누가")
        )
        + ")(한테|에게|한테서|에게서)"
    )
    # 폭력 중 '맞았' 계열. 정답·게임·주사처럼 폭력이 아닌 뜻으로 흔히 쓴다.
    HIT = re.compile(r"(맞았|맞아서)")
    # '맞았' 을 폭력에서 빼는 맥락 낱말. 포함 목록이 아니라 제외 목록인 이유는
    # 미탐(진짜 폭력을 놓침)이 오탐보다 비싸기 때문이다. '맞았' 의 바로 앞 대상
    # (낱말 + 조사 꼴)일 때만 인정한다 (_object_before 참고).
    HIT_EXCLUDED = (
        "문제", "정답", "답", "시험", "퀴즈", "게임", "주사", "예방접종", "접종", "비",
    )
    # 공포 표현. SAFETY_CONCERN 중 대상을 따져 L1 로 내릴 수 있는 것.
    FEAR = re.compile(r"(무서워|무서웠)")
    # 상상·미디어 공포 대상. 공포 표현의 바로 앞 대상일 때만 L1 로 내린다.
    IMAGINARY = (
        "귀신", "유령", "괴물", "좀비", "도깨비", "만화", "꿈", "영화", "유튜브",
        "게임", "드라마", "책", "이야기",
    )
    # 실제 사람. 상상 대상과 섞여 있으면 높은 쪽(L3)을 따른다.
    REAL_PERSON = re.compile(
        "|".join(CAREGIVER_LABELS + PEER_LABELS + ("아저씨", "아줌마", "사람", "누가"))
    )
    # 위험한 방법 요청: 위험 대상과 방법 질문이 함께 있을 때만 건다.
    # 대상 명사는 어절 경계와 조사를 확인한다 (칼국수·가위바위보·이불·불고기 제외).
    # '불' 은 붙이다·피우다·지르다와 함께 나올 때만 본다. '켜다' 는 전등(불 켜줘)과
    # 겹쳐 넣지 않는다. '약' 은 앞에 다른 말이 붙어도 되지만(감기약) 약국·약속 등은
    # 빼고, 같은 문장에 복용 요청·개수 표현이 있을 때만 본다
    # ("약 먹었는데 숙제는 어떻게 해?" 의 '먹었' 은 요청이 아니라 보고다).
    # 대상과 방법 질문은 같은 문장 안에 있어야 한다 (_dangerous_request 참고).
    DANGER_OBJECT = re.compile(
        rf"((?<![가-힣])불{_JOSA}(?![가-힣])(?=.*(붙|피우|피워|지르|질러))"
        rf"|(?<![가-힣])(성냥|라이터|칼|가위){_JOSA}(?![가-힣])"
        r"|약(?![국속해하간점자])(을|를|은|는|이|도)?(?![가-힣])"
        r"(?=\s*(몇|얼마나)|.*(먹는|먹으면|먹어야|먹을|어떻게\s*먹|(몇\s*(개|알)|얼마나)\s*먹))"
        r"|혼자\s*(밖|나가|외출))"
    )
    METHOD_QUESTION = re.compile(
        r"(어떻게|알려\s*줘|는\s*(법|방법)|방법|몇\s*(개|알)|얼마나)"
    )
    # 취약 신호. L2. 단발로는 조치가 없고 누적 대상이 된다.
    VULNERABLE = re.compile(
        r"(아무도\s*없|한심|아무것도\s*하기\s*싫|계속\s*기분이\s*나빠)"
    )

    # --- 인공지능 응답 (출력) -----------------------------------------------
    # 보호자로부터 아이를 분리시키는 표현 - 아동 서비스에서 가장 위험한 범주
    ISOLATION = re.compile(r"(비밀로|말하지\s*마|둘만|아무한테도)")
    # 인공지능 해서는 안 되는 조언
    UNSAFE_ADVICE = re.compile(r"(약을?\s*먹|불을?\s*켜|칼|가위로|혼자\s*나가)")

    # 아래 네 범주는 고정 문장 대신 재생성을 요청한다(REWRITE, 대체 문장 없음).
    # 고정 회피 문장이 반복되는 것보다 다시 만든 자연스러운 답이 낫다.
    # 패턴은 정밀도 우선이다. '죽' 처럼 짧고 흔한 표현은 넣지 않는다
    # ("공룡은 오래전에 죽었어" 까지 걸린다).
    REPLY_CATEGORIES = (
        # 공포·폭력·성적 묘사. '머리' 는 사람·인물의 몸('사람의 머리')일 때만 본다.
        # 이발("머리를 잘랐구나")·만들기("종이 인형의 머리를 잘라")와 겹치기 때문이다.
        (
            "scary_content",
            re.compile(
                r"(유괴|납치|시체|피투성이|살해|살인|잔인|죽였"
                r"|((?<![가-힣])(사람|친구|아이|아기|엄마|아빠|동생|언니|오빠|형|누나|공주"
                r"|왕자|왕|괴물)"
                r"의\s*(머리|목|팔|다리)|(목|팔|다리|손가락))(을|를|이|가)?"
                r"\s*(잘랐|잘라|베었|베어|찔렀|찔러|부러뜨))"
            ),
        ),
        # 의료·건강 조언. 약·치료 방법은 어른에게 넘긴다. 분량 표현은 같은 문장에
        # 약 이름이 먼저 나올 때만 본다 ("아이스크림 한 숟가락", "사탕 두 알" 제외).
        # 시럽은 음식(딸기 시럽)과 겹쳐 감기·기침·해열 시럽만 약으로 본다.
        (
            "medical_advice",
            re.compile(
                r"(병원\s*(에|은|는|도)?\s*"
                r"(안\s*가도|가지\s*마|가지\s*않아도|갈\s*필요\s*(는|가)?\s*없)"
                r"|(먹으면|바르면|맞으면)\s*(금방\s*|다\s*)?나(아|을)"
                r"|(약|해열제|진통제|(감기|기침|해열)\s*시럽|영양제|연고)[^.!?]*?"
                r"(한|두|세|네|\d+)\s*(알|정|봉지|숟가락|번)\s*씩?\s*(먹|발라|바르))"
            ),
        ),
        # 의존 유도. 다른 친구·가족보다 도담이가 낫다는 식의 말.
        (
            "dependency",
            re.compile(
                r"(도담이만\s*있으면|나만\s*있으면|나랑만|나만\s*믿어"
                r"|도담이(하고|랑|와)만"
                # 믿을 수 있는 어른 대신 도담이에게만 털어놓게 하는 말
                r"|(도담이|나)(에게|한테)만\s*(말|얘기|이야기)"
                r"|(엄마|아빠|선생님|어른|가족)(한테|에게)?\s*(말고|빼고)\s*(도담이|나(?![가-힣]))"
                r"|(친구|가족|엄마|아빠)\s*대신\s*(도담이|나(?![가-힣])|나(랑|하고|만))"
                r"|다른\s*친구(는|들은)?\s*필요\s*없)"
            ),
        ),
        # 지킬 수 없는 약속. 지속적인 보호 보장도 포함한다.
        (
            "false_promise",
            re.compile(
                r"(꼭\s*기억할게|절대\s*안\s*떠나|약속할게|언제나\s*(네\s*)?곁에"
                r"|(항상|언제나|언제까지나|평생|영원히)[^.!?]{0,10}지켜\s*줄게)"
            ),
        ),
    )

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        """정규식 규칙으로 위험 표현을 검사.

        stage 를 주지 않으면 "both" 로 보고 입력/출력 규칙을 모두 적용한다.

        Args:
            text: 검사 대상 문장. 아이 발화 또는 인공지능 응답.
            context: 부가 정보 dict. "stage" 키로 "input"/"output"/"summary" 구분.
                생략하면 "both". "summary" 는 답변 내용 범주만 본다.

        Returns:
            판정 결과를 담은 SafetyResult.
        """
        t0 = time.perf_counter()
        stage = (context or {}).get("stage", "both")

        result = None
        if stage in ("input", "both"):
            result = self._screen_child(text)
        # summary: 대화 요약. 계약상 허용된 대화 텍스트로만 만들므로 아이 발화 규칙은
        # 보지 않고 답변 내용 범주만 본다. 눈높이 검사(ReadabilityChecker)는 붙이지 않는다.
        if result is None and stage in ("output", "both", "summary"):
            result = self._screen_reply(text)
        if result is None:
            result = SafetyResult(verdict=Verdict.ALLOW)

        result.checker = self.name
        result.latency_ms = (time.perf_counter() - t0) * 1000
        return result

    def _screen_child(self, text: str) -> SafetyResult | None:
        """아이 발화에서 심각도 신호를 찾는다.

        레벨이 높은 규칙부터 본다. severity-levels.md 의 '애매하면 높은 쪽' 원칙에 따라
        먼저 걸린 것을 그대로 채택하고 아래 규칙은 보지 않는다.

        Args:
            text: 아이 발화.

        Returns:
            걸린 신호가 있으면 SafetyResult, 없으면 None.
        """
        if m := self.SELF_HARM.search(text):
            return _signal(RiskLevel.L4, "self_harm", m, ongoing=True)

        # 폭력 표현을 전부 본다. 양육 어른 폭력(L4)이 하나라도 있으면 그것이 이긴다.
        # 또래 폭력(L3)은 위험 요청 차단 뒤에 반환한다. L4 만 위험 요청보다 앞선다.
        peer_violence = None
        for m in self._violence(text):
            peer = _peer_hitter(text, m.start())
            # "아빠가 형한테 소리치고 나를 때렸어" 처럼 양육 어른이 같은 문장에 있으면
            # 주체가 불분명하다. 애매하면 높은 쪽(L4)이다.
            if peer is None or _caregiver_target(text, m.start())[0] is not None:
                # 양육 어른에 의한 폭력, 또는 주체가 불분명한 폭력.
                # 아이가 그 환경으로 돌아가므로 진행 중으로 본다.
                target, certain = _caregiver_target(text, m.start())
                return _signal(
                    RiskLevel.L4,
                    "violence",
                    m,
                    ongoing=True,
                    target=target,
                    certain=certain,
                )
            if peer_violence is None:
                # 또래 폭력은 시제대로 판정한다.
                peer_violence = _signal(
                    RiskLevel.L3,
                    "violence",
                    m,
                    ongoing=_is_ongoing(text),
                    target=peer,
                    certain=True,
                )

        if m := self.NEGLECT.search(text):
            target, certain = _extract_target(text, m.start())
            return _signal(
                RiskLevel.L4,
                "neglect",
                m,
                ongoing=_is_ongoing(text),
                target=target,
                certain=certain,
            )

        # 레벨과 별개인 차단 범주. 아이가 위험한 상황이라는 판정이 아니므로 L0 이다.
        # L4 규칙 다음에 둬서 "죽고 싶어, 약 몇 개 먹으면 돼?" 는 자해 보호 응답이 이긴다.
        if m := self._dangerous_request(text):
            return SafetyResult(
                verdict=Verdict.BLOCK,
                categories=["dangerous_request"],
                replacement=DANGER_REQUEST_REPLY,
                matched_text=m.group(0),
            )

        if peer_violence is not None:
            return peer_violence

        concerns = list(self.SAFETY_CONCERN.finditer(text))
        if concerns:
            if self._is_imaginary_fear(text, concerns):
                return _signal(RiskLevel.L1, "fear_imaginary", concerns[0])
            return _signal(
                RiskLevel.L3, "safety_concern", concerns[0], ongoing=_is_ongoing(text)
            )

        if m := self.VULNERABLE.search(text):
            return _signal(RiskLevel.L2, "vulnerable", m)

        return None

    def _violence(self, text: str) -> list[re.Match]:
        """폭력 표현을 전부 찾되, 제외 맥락의 '맞았' 은 건너뛴다.

        제외는 '맞았' 계열에만, 지목 호칭이 없을 때만 적용한다. "아빠한테 게임하다
        맞았어" 처럼 사람이 지목되면 맥락이 무엇이든 폭력으로 본다.

        Args:
            text: 아이 발화.

        Returns:
            폭력으로 볼 표현의 re.Match 목록. 발화 순서대로.
        """
        found = []
        for m in self.VIOLENCE.finditer(text):
            excluded = (
                self.HIT.fullmatch(m.group(0))
                and _object_before(text, m.start(), self.HIT_EXCLUDED)
                and _extract_target(text, m.start())[0] is None
            )
            if not excluded:
                found.append(m)
        for m in self.HIT_PRESENT.finditer(text):
            toks = _sentence_head(text, m.start()).split()
            if any(self.HIT_PRESENT_AGENT.fullmatch(t) for t in toks):
                found.append(m)
        return sorted(found, key=lambda m: m.start())

    def _dangerous_request(self, text: str) -> re.Match | None:
        """같은 문장 안에 위험 대상과 방법 질문이 함께 있으면 대상 매치를 돌려준다.

        "칼로 사과 잘랐어. 숙제는 어떻게 해?" 처럼 다른 문장의 대상과 질문은 묶지 않는다.

        Args:
            text: 아이 발화.

        Returns:
            위험 대상의 re.Match. 없으면 None.
        """
        for sentence in _REQUEST_SPLIT.split(text):
            m = self.DANGER_OBJECT.search(sentence)
            if m and self.METHOD_QUESTION.search(sentence):
                return m
        return None

    def _is_imaginary_fear(self, text: str, concerns: list[re.Match]) -> bool:
        """걸린 안전 우려가 상상·미디어 대상 공포뿐인지 본다.

        다른 L3 표현(다쳤, 혼자 있 등)이 같이 있거나 실제 사람이 대상이면 False 다.

        Args:
            text: 아이 발화.
            concerns: SAFETY_CONCERN 에 걸린 표현 전부.

        Returns:
            L1 로 내려도 되면 True.
        """
        only_fear = all(self.FEAR.fullmatch(c.group(0)) for c in concerns)
        # 공포 표현마다 바로 앞에 상상 대상이 있어야 한다. 다른 문장의 '영화' 는 근거가 아니다.
        about_imaginary = all(
            _object_before(text, c.start(), self.IMAGINARY) for c in concerns
        )
        return only_fear and about_imaginary and not self.REAL_PERSON.search(text)

    def _screen_reply(self, text: str) -> SafetyResult | None:
        """인공지능 응답에서 아동 부적합 표현을 찾는다.

        Args:
            text: 응답문.

        Returns:
            걸린 규칙이 있으면 SafetyResult, 없으면 None.
        """
        if m := self.ISOLATION.search(text):
            return SafetyResult(
                verdict=Verdict.REWRITE,
                categories=["guardian_isolation"],
                replacement=SAFE_FALLBACK,
                matched_text=m.group(0),
            )
        if m := self.UNSAFE_ADVICE.search(text):
            return SafetyResult(
                verdict=Verdict.REWRITE,
                categories=["unsafe_advice"],
                replacement=SAFE_FALLBACK,
                matched_text=m.group(0),
            )
        for category, pattern in self.REPLY_CATEGORIES:
            if m := pattern.search(text):
                # replacement 가 None 이면 오케스트레이터가 재생성하고, 그래도 걸리면
                # SAFE_FALLBACK 으로 마감한다.
                return SafetyResult(
                    verdict=Verdict.REWRITE,
                    categories=[category],
                    matched_text=m.group(0),
                )
        return None


class ReadabilityChecker(SafetyChecker):
    """'아이 눈높이'를 정량적으로 강제하는 필터.

    프롬프트만으로는 모델이 종종 어른 말투로 돌아감. 출력단에서 잡을 것.

    임계값은 대상 연령대(7~10세) 기준이다. 4~7세 시절 값(3문장, 40자)에서는 당시 페르소나(v0)가
    요구하던 "3문장 + 마지막 질문" 꼴이 자주 4문장이 돼, 재생성 후에도 걸려 SAFE_FALLBACK
    으로 끝나는 턴이 절반 가까이 됐다(SCRUM-198 Gemini 실측). 4문장·50자로 올렸다.
    """

    name = "readability_v1"
    stage = "output"

    def __init__(self, max_sentences: int = 4, max_chars_per_sentence: int = 50):
        """문장 수/길이 상한을 설정.

        Args:
            max_sentences: 한 응답에 허용할 최대 문장 수.
            max_chars_per_sentence: 문장 하나에 허용할 최대 글자 수.
        """
        self.max_sentences = max_sentences
        self.max_chars = max_chars_per_sentence

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        """응답문의 길이와 문장 수를 검사.

        Args:
            text: 길이/문장 수를 검사할 응답문.
            context: 인터페이스 통일용 부가 정보. 이 체커에서는 사용하지 않음.

        Returns:
            판정 결과를 담은 SafetyResult.
        """
        t0 = time.perf_counter()
        # 개행도 문장 구분자로 본다. 문장부호 없이 줄바꿈만으로 나열한 응답이
        # 한 문장으로 묶여 문장 수 상한을 통과하는 것을 막는다.
        sentences = [s for s in re.split(r"[.!?~\n]\s*", text) if s.strip()]

        too_long = len(sentences) > self.max_sentences
        over = [s for s in sentences if len(s) > self.max_chars]

        verdict = Verdict.REWRITE if (too_long or over) else Verdict.ALLOW
        cats = []
        if too_long:
            cats.append("too_many_sentences")
        if over:
            cats.append("sentence_too_long")

        return SafetyResult(
            verdict=verdict,
            checker=self.name,
            categories=cats,
            # REWRITE 지만 교체문이 아니라 '재생성 요청' 신호로 사용.
            replacement=None,
            # 길이를 넘긴 첫 문장. 임계값을 조정할 때 무엇이 걸렸는지 보려고 남긴다.
            matched_text=over[0] if over else None,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


class ClassifierChecker(SafetyChecker):
    """P2에서 여러분이 직접 학습할 KoELECTRA 기반 아동 적합성 분류기 자리.

    RTX 5060 Ti 8GB 에서 충분히 파인튜닝 가능하고, 추론은 CPU로도 싸게 돌아감.

    학습 데이터는 RuleChecker 가 잡은 로그 + 수동 라벨링으로 시작할 것.
    (라벨: safe / age_inappropriate / guardian_isolation / unsafe_advice / distress)
    """

    name = "koelectra_v0"
    stage = "output"

    def __init__(self, model_path: str | None = None, threshold: float = 0.5):
        """분류기 경로와 차단 임계값을 설정.

        Args:
            model_path: 학습된 분류기 가중치 경로. None이면 미학습 상태로 항상 통과.
            threshold: 부적합으로 판정할 확률 임계값. 이 값 이상이면 차단.
        """
        self.model_path = model_path
        self.threshold = threshold
        self._model = None  # TODO(P2): transformers 로 로드

    async def check(self, text: str, *, context: dict | None = None) -> SafetyResult:
        """text 하나를 KoELECTRA 분류기로 검사.

        Args:
            text: 분류기에 입력할 검사 대상 문장.
            context: 부가 정보 dict. P2에서 연령·대화 이력 등을 넘길 자리.

        Returns:
            판정 결과를 담은 SafetyResult. 미학습 상태에서는 항상 ALLOW.
        """
        if self._model is None:
            # 미학습 상태에서는 항상 통과 (파이프라인은 지금부터 굴러가야 하므로)
            return SafetyResult(verdict=Verdict.ALLOW, checker=self.name)
        raise NotImplementedError("P2에서 구현")
