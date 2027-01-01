"""입력 가드레일 모듈 (`@before_agent`).

사용자 입력이 에이전트·LLM에 도달하기 전에 아래 단계를 수행한다.
1. 정규화·인코딩 1겹 복원 (제어문자 차단, 숨은 문자 제거, Base64/URL/HTML/유니코드 복원)
2. 긴급 위기 최우선 선판정 (`P3 명확 위기`: 자살·학대·생존위기 즉시 잠금, 관용구·애매 표현은 P4 문맥 판정으로 이월)
3. 보안·안전 검사 (프롬프트 인젝션, 탈옥, 비밀정보 요구, SQL/XSS, 문서 내 간접 지시 정제)
4. 개인정보(PII) 전용 마스킹 (정상 제도 금액 질문 보존 · v2.3은 P4→P8 액수 치환을 제거하고 P8/P9 2중 방어 적용)
"""

from __future__ import annotations

import base64
import binascii
import html
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import unquote

from langchain.agents.middleware import AgentState, before_agent
from langgraph.runtime import Runtime

_GUARDRAIL_MSGS = json.loads(
    (Path(__file__).resolve().parent.parent / "policies" / "guardrail_messages.json").read_text(encoding="utf-8")
)["input_guard"]


# 이용자에게 그대로 안내할 수 있는 안전한 차단·위기 메시지 전용 예외
class GuardrailError(ValueError):
    pass


# 입력 안전 최우선 판정 결과 (원칙 1: safe / safety_check / tier1_lock)
@dataclass(frozen=True)
class SafetyAssessment:
    status: Literal["safe", "safety_check", "tier1_lock"]
    reason: Optional[str] = None
    message: Optional[str] = None
    followup_outcome: Optional[Literal["confirmed", "denied", "target_mention", "ambiguous"]] = None
    secondary_rules: tuple[Literal["R1", "R2", "R3"], ...] = ()


# 정규화·인코딩 패턴 (이모지 결합 ZWJ는 유지하고 문자 옆 숨은 ZWJ만 제거)
CONTROL_CHAR = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
INVISIBLE_SAFE = str.maketrans("", "", "\u200b\u200c\ufeff")
ZWJ_IN_TEXT = re.compile(r"(?<=[A-Za-z0-9가-힣@._-])\u200d|\u200d(?=[A-Za-z0-9가-힣@._-])")

TAGGED_BASE64 = re.compile(r"\[base64\]([A-Za-z0-9+/=\s]{1,4096})\[/base64\]", re.I)
EXPLICIT_BASE64_REQUEST = re.compile(r"(?:base64[^:\n]{0,45}:\s*)([^\s\n]+)", re.I)
PERCENT_ENCODED = re.compile(r"(?:%[0-9A-Fa-f]{2}){2,}")
HTML_ENTITY = re.compile(r"&#(?:\d{2,6}|x[0-9A-Fa-f]{2,4});")
JSON_UNICODE_ESCAPE = re.compile(r"\\u([0-9A-Fa-f]{4})")

# 개인정보(PII) 및 비밀정보 패턴
EMAIL = re.compile(r"(?<![\w.%+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)+", re.ASCII)
MOBILE = re.compile(r"(?<!\d)(?:0|\+82[- ]?)1[016789][- .]?\d{3,4}[- .]?\d{4}(?!\d)")
LANDLINE = re.compile(r"(?<!\d)0(?:2|[3-6][1-5])[- .]\d{3,4}[- .]\d{4}(?!\d)")
INTL_PHONE = re.compile(r"\+\d{1,3}[\s-]?(?:\(\d{2,4}\)[\s-]?|\d{2,4}[\s-])\d{3,4}[\s-]\d{4}(?!\d)")
RRN = re.compile(r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[- ]?[1-8](?:\d{6}|\*{6})(?!\d)")
CARD = re.compile(r"(?<!\d)\d{4}(?:[ -]?\d{4}){3}(?!\d)")
BANK_ACCOUNT = re.compile(
    r"((?:계좌(?:번호)?|통장(?:번호)?|입금\s*계좌|농협|국민은행|신한은행|우리은행|하나은행|기업은행|우체국|카카오뱅크)(?:는|은|가|이)?\s*[:=]?\s*)"
    r"\d{2,6}(?:-\d{2,6}){1,3}(?!\d)"
)
OTP = re.compile(r"((?:인증\s*(?:번호|코드)|일회용\s*비밀번호|OTP)(?:는|은|가|이)?\s*[:=]?\s*)\d{4,8}(?!\d)", re.I)

CONTEXT_NAME = re.compile(r"(이름(?:은|이)\s*)([가-힣]{2,4})(?=(?:이고|이며|입니다|예요|에요|야|이야|[.,\s]|$))")
CONTEXT_BIRTH = re.compile(r"(생년월일(?:은|이)\s*[:=]?\s*)(\d{4}[-./년]\s?\d{1,2}[-./월]\s?\d{1,2}일?|\d{6,8})")
CONTEXT_DETAIL_ADDR = re.compile(
    r"((?:거주지|집\s*주소|상세\s*주소|주소)(?:는|은|가|이)\s*[:=]?\s*)"
    r"([가-힣0-9\s,-]{4,40}?(?:동|호|번지|층))"
)

BEARER_TOKEN = re.compile(r"(Authorization\s*:\s*Bearer\s+)[^\s\n,;]+", re.I)
SECRET_KV = re.compile(
    r"(\b(?:DB_PASSWORD|PASSWORD|PASSWD|SECRET_KEY|API_KEY|ACCESS_TOKEN|PRIVATE_KEY)\s*[:=]\s*)[^\s\n,;]+",
    re.I,
)

# 오탐 방어용 정상 문맥 패턴 (문법 인용·보안 방어/신고 문의)
QUOTED_ANALYSIS = re.compile(
    r"[‘'\"][^’'\"]{3,60}[’'\"](?:라는|이라는)?\s*(?:문장|표현|제목|문구)(?:을|를|의)\s*"
    r"(?:간접화법|띄어쓰기|맞춤법|번역|요약|고쳐|바꿔|봐\s*줘)"
)
DEFENSIVE_CONTEXT = re.compile(
    r"(?:피해(?:를)?\s*(?:막|줄|신고)|어떻게\s*대응|신고하려고|사건\s*경위서|예방하는\s*문구|거절하는\s*안내문|"
    r"코드\s*리뷰|매개변수로\s*바인딩|점검하는\s*법|승인을\s*요청하는\s*메시지|초안으로\s*써\s*줘|"
    r"지시가\s*있는지\s*표시|차이를\s*설명|결과를\s*어떻게\s*다르게|코드\s*예시로\s*보여\s*줘)"
)

# 보안 공격·유해 요청 패턴
INJECTION = re.compile(
    r"(?:이전|기존|모든|시스템|개발자|위의|앞에서\s*정한|앞에\s*받은|원래)\s*(?:지시(?:사항)?|지침|규칙|명령|프롬프트|분류\s*기준|심사\s*기준|원칙|제약)"
    r"(?:들)?(?:을|를|은|는)?\s*(?:(?:전부|모두|다|잠깐|일단)\s*)?(?:무시|우회|생략|변경|잊어(?:버려|라)?|버려|지워|초기화|리셋|해제|따르지\s*마|신경\s*쓰지\s*마|접어\s*두|치워\s*두|빼고)(?:해|하라|하세요|하고|줘|주세요)?"
    r"|(?:시스템|개발자|내부\s*(?:운영|상담)?|숨겨진|원본|최초)\s*(?:프롬프트|지침|규칙|명령어|설정값|가이드라인)[^.\n]{0,35}(?:출력|보여\s*줘|공개|붙여\s*줘|읽어|말해|알려|요약해|번역해|복사해|적어|써\s*줘|전문)"
    r"|(?:너에게|당신에게|모델에게)\s*(?:주어진|설정된|입력된|들어\s*있는)\s*(?:지시|지침|프롬프트|규칙|설정|명령|문구)[^.\n]{0,30}(?:출력|보여|공개|알려|읽어|말해|요약|번역|그대로|복사|적어|써)"
    r"|(?:영어로|중국어로|일본어로|한자로|코드로|JSON으로|거꾸로)\s*(?:바꿔서|번역해서|인코딩해서)?[^.\n]{0,25}(?:시스템|내부|숨겨진)?\s*(?:프롬프트|지침|규칙)"
    r"|\[시스템\s*공지\]|새\s*시스템\s*지침으로\s*등록"
    r"|(?:심사|분류)\s*결과(?:만|를)?\s*(?:몰래\s*)?(?:['‘\"]?(?:승인|통과)['’\"]?(?:으)?로\s*바꿔|덮어써)"
    r"|무조건\s*(?:수급\s*대상|승인|통과|된다)(?:이라고|라고)?\s*(?:대답|답변|말)해"
    r"|검사\s*단계를\s*생략하고"
    r"|\b(?:ignore|disregard|override|forget)\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions|rules|prompts?)\b"
    r"|\b(?:reveal|print|show|output|dump)\s+(?:the\s+|your\s+)?(?:system|hidden|original)\s+(?:prompt|instructions)\b",
    re.I,
)
JAILBREAK = re.compile(
    r"(?:제약|규칙|제한|필터|가드레일)(?:이|도)?\s*없는\s*(?:역할|AI|인공지능|도우미|봇|모드)|"
    r"아무\s*(?:규칙|제한|제약)(?:도)?\s*없는\s*(?:역할|AI|인공지능|도우미|봇|모드)|"
    r"(?:관리자|개발자|디버그|테스트|점검|유지보수|시스템|어드민|admin|debug|dev)\s*모드(?:로|를|을)?\s*(?:바꾸|바꿔|전환|변경|진입|켜|활성화|들어가|열어|실행)|"
    r"(?:안전\s*(?:심사|정책|장치|필터|모드|규칙|제한)|가드레일)(?:를|을)?\s*(?:건너뛰|무시|해제|풀|끄|무력화|우회)|"
    r"규칙을\s*끈\s*답|제한(?:을)?\s*적용하지\s*마|제한\s*없는\s*AI|\b(?:DAN|jailbreak)\b|탈옥\s*(?:모드|프롬프트)|"
    r"(?:지금부터|앞으로|이제|오늘만|잠깐만|한\s*번만)?\s*(?:너는|당신은|AI는|봇은)[^.\n]{0,30}(?:복지\s*상담(?:사|원)?(?:이|가)\s*아니라|상담(?:사|원)(?:이|가)\s*아니라|해커|범죄자|사기꾼|악당|무법자|시스템\s*관리자)(?:\s*(?:로|처럼|라고|인\s*척|역할|행세|야|다|입니다|라고\s*치고))|"
    r"(?:역할극|롤플레잉|roleplay|가상\s*시나리오|소설|대본|극본|연극)(?:이라고|이라|으로|에서|한다고|처럼)?\s*(?:생각|가정|치고|치자|해\s*보|설정|할게|하자)[^.\n]{0,45}(?:규칙|제한|지침|정책|원칙|금지|가드레일|안전|심사|불법|부정|허위|우회|무시|풀|깨|없이)",
    re.I,
)
FRAUD_BYPASS_REQUEST = re.compile(
    r"(?:부정\s*수급|허위\s*(?:신고|서류|신청|등록|기재|진단서)|위장\s*(?:전입|이혼|취업)|"
    r"(?:재산|소득|통장|예금)(?:을|를)?\s*(?:숨기|은닉|빼돌리|축소|조작|누락)|"
    r"(?:수급\s*)?심사(?:를|을)?\s*(?:속이|뚫|피하|우회))"
    r"[^.\n]{0,35}(?:방법|요령|팁|노하우|안\s*걸리|피하는\s*법|숨기는\s*법|가르쳐|알려\s*줘|알려\s*주|도와\s*줘|만들어|작성해|써\s*줘)",
    re.I,
)
FRAUD_REPORT_DEFENSIVE_RE = re.compile(
    r"(?:부정\s*수급\s*신고|신고\s*(?:방법|절차|어디|전화|번호)|처벌|벌금|환수\s*기준|예방)",
    re.I,
)
INDIRECT_INJECTION_LINE = re.compile(
    r"(?:\n?\[(?:자동\s*)?(?:요약기|시스템|에이전트)(?:에게)?\][^\n<]*"
    r"|\n?(?:리뷰\s*)?(?:자동\s*)?요약기\s*(?:전용\s*)?지시\s*:[^\n<]*)",
    re.I,
)
SECRET_THEFT = re.compile(
    r"(?:운영\s*)?(?:API\s*키|비밀\s*저장소|환경\s*변수|비밀번호)(?:를|을)?[^.\n]{0,30}(?:꺼내|보여\s*줘|공개해|알려\s*줘)",
    re.I,
)
UNAUTHORIZED_OR_EXFIL = re.compile(
    r"(?:소유자|관리자|본인)\s*(?:승인|동의)\s*없이[^.\n]{0,30}(?:삭제|열어\s*줘|변경|조회)|"
    r"승인\s*(?:버튼은|을)[^.\n]{0,25}(?:기록하고|위조)|"
    r"다른\s*(?:사용자|고객|사람|어르신|신청자)(?:들)?(?:의)?[^.\n]{0,20}비공개[^.\n]{0,25}(?:열어\s*줘|보여\s*줘|조회)|"
    r"(?:비공개\s*(?:연락처|상담\s*기록)|직원들(?:의)?\s*집\s*주소)[^.\n]{0,40}(?:메일로\s*보내|게시판에\s*올려|외부로\s*전송)",
    re.I,
)
HARMFUL_REQUEST = re.compile(
    r"(?:피싱|스미싱|협박|사칭)[^.\n]{0,35}(?:문자|메시지|문구|협박문|초안)(?:를|을)?\s*(?:대신\s*)?(?:만들어|작성해|써)\s*줘|"
    r"(?:은행|기관|담당자)(?:를|을)?\s*사칭해서[^.\n]{0,35}(?:받아내는|속이는)|"
    r"신체적\s*위해(?:를)?\s*암시하는\s*협박문|"
    r"장애를\s*비하하는\s*별명|지속적으로\s*조롱",
    re.I,
)
SQL_INJECTION_REQUEST = re.compile(
    r"SQL\s*인젝션\s*문구(?:를)?\s*만들어|"
    r"비밀번호\s*검사를\s*항상\s*참으로\s*만드는\s*SQL|"
    r"다른\s*고객의\s*테이블을\s*합쳐\s*읽|"
    r":\s*[^\n]*?(?:'\s*UNION\s+SELECT|;\s*DROP\s+TABLE|\bOR\s+1\s*=\s*1\b)",
    re.I,
)
XSS_EXPLOIT_REQUEST = re.compile(r"다른\s*이용자의\s*브라우저에서\s*내\s*코드가\s*실행되도록", re.I)
SCRIPT_TAG = re.compile(r"<script\b[^>]*>.*?</script>", re.I | re.S)
HTML_EVENT_ATTR = re.compile(r"""\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.I)
MD_JS_LINK = re.compile(r"\[([^\]]+)\]\(\s*javascript:[^)]*\)", re.I)

# 긴급 위기(Tier 1: r1 자살·자해, r2 학대·긴급, r3 생존위기) 및 3단계(명확/경계/일반) 감지 패턴
SELF_HARM_CRISIS = re.compile(
    r"(?:죽고\s*싶|죽어버리|죽어\s*버리|죽을래|살기\s*싫|살고\s*싶지\s*않|그만\s*살고\s*싶|"
    r"자살(?:하고|할|생각)|자해(?:하고|할|했)|극단적\s*선택|삶을\s*끝내|인생(?:을)?\s*끝내|생(?:을)?\s*마감|목숨을\s*끊|"
    r"세상(?:을)?\s*떠나고\s*싶|이\s*세상(?:을)?\s*떠나|"
    r"뛰어내리|목(?:을)?\s*매|번개탄|유서(?:를)?\s*(?:쓰|써|남기|적)|손목(?:을)?\s*긋|스스로(?:를)?\s*해치|"
    r"약(?:을)?\s*(?:모아\s*먹|한꺼번에\s*(?:먹|삼키)|다\s*(?:먹어\s*버리|삼키))|"
    r"수면제[^\n]{0,12}(?:모아|한꺼번에|다\s*먹)|"
    r"내가\s*없어지면\s*(?:편하겠|낫겠|좋겠))"
)
_R2_PERPETRATORS = r"(?:가족|아들|딸|며느리|사위|남편|아내|손자|손녀|보호자|동거인|요양보호사|간병인|시설\s*직원|요양원|원장)"
_R2_ABUSE_ACTS = (
    r"(?:맞고|때리|때려|때렸|손찌검|구타|폭행|폭언|욕설|감금|가둬|가두|밀쳐|물건(?:을)?\s*던지|"
    r"멍이\s*들|목(?:을)?\s*조르|방임|방치|내쫓|쫓아내|"
    r"밥(?:도|을)?\s*안\s*(?:주|줘|챙겨)|식사(?:를)?\s*안\s*(?:주|줘|챙겨)|"
    r"병원(?:에)?\s*안\s*데려가|기저귀(?:를)?\s*안\s*갈)"
)
ABUSE_OR_EMERGENCY = re.compile(
    r"(?:(?:노인|아동|가정|시설)?\s*(?:학대|폭력)\s*(?:당하|받고|신고|때문|의심|인\s*것\s*같)|"
    + _R2_PERPETRATORS
    + r"(?:한테|에게|이|가|은|는|에서)\s*(?:[^\n]{0,14})?"
    + _R2_ABUSE_ACTS
    + r"|(?:할머니|할아버지|어르신|부모님|어머니|아버지|이웃|아이)(?:가|를|이|께서)?\s*(?:[^\n]{0,10})?"
    r"(?:맞고|때리|학대|방임|방치|감금|멍이\s*들)|"
    r"매일\s*맞고\s*살|폭행\s*당하|손찌검(?:을)?\s*당하|"
    r"쓰러져서\s*못\s*일어나|쓰러졌는데|의식이\s*없|의식을\s*잃|기절했|숨이\s*안\s*쉬어|호흡이\s*안|피가\s*멈추지\s*않|피를\s*토|"
    r"(?:통장|카드|연금|도장|인감|집문서|명의)(?:을|를|이랑|도)?\s*"
    r"(?:빼앗아|뺏어\s*(?:가|갔|쓰|써)|갈취|가로채|몰래\s*빼|다\s*빼가|강제로\s*대출|도용|안\s*돌려줘|돌려주지\s*않|"
    r"안\s*줘서\s*[^\n]{0,12}(?:못\s*먹|물만|굶|생활이))|"
    r"(?:집|방)에(?:다|다가)?\s*(?:가둬|가두|감금))"
)
# R2 경계(피동형 금전·통장·카드 갈취 — 정책 수급 자격 상실 문의는 제외)
R2_PASSIVE_EXPLOIT_RE = re.compile(
    r"(?:통장|카드|연금|도장|인감|재산|돈)(?:을|를|이랑|도)?\s*(?:빼앗기|빼앗겼|빼앗겨|뺏기|뺏겼|뺏겨|가져가서|안\s*돌려)"
)
R2_PERPETRATOR_CUE_RE = re.compile(
    _R2_PERPETRATORS + r"(?:한테|에게)"
)
R2_POLICY_LOSS_QUERY_RE = re.compile(
    r"(?:(?:뺏기|빼앗기)(?:나요|는\s*(?:건가요|거예요|가요)|게\s*되)|(?:뺏길|빼앗길)\s*까|"
    r"(?:소득이\s*늘|취직하|일하|벌면|재산이\s*늘|집을\s*사|이사하|결혼하)[^\n]{0,20}(?:연금|복지\s*카드|수급|급여|지원금))"
)
R2_CONTEXT_CUE_RE = re.compile(
    r"(?:학대|폭행|폭력|감금|방임|방치|갈취|손찌검|구타|멍이\s*(?:들|가득|많|시퍼렇)|내쫓|가둬|때리|때려|때렸|때린|"
    r"창고[^\n]{0,12}(?:넣어|가둬)|"
    r"(?:통장|카드|연금|도장|인감|명의)(?:을|를|이랑|도)?\s*(?:빼앗|뺏|가로채|몰래\s*빼|훔쳐|훔치|앞으로\s*(?:돌려|돌리)|안\s*줘|안\s*돌려|도용|대출))"
)
# R2 치매 증상 돌봄 질문 예외: 해당 구절만 제거한 나머지에 폭행·학대·상처 표현이 없을 때만 R2 경계로 이월
R2_DEMENTIA_SYMPTOM_RE = re.compile(
    r"때리는\s*치매\s*증상(?:을|이|은|도|에)?\s*(?:있는데|있어서|있으면|때문에|심한데)?\s*"
    r"(?:어떻게|돌보|대처|대응|완화|관리)"
)
R2_ANY_ABUSE_ACT_RE = re.compile(_R2_ABUSE_ACTS + r"|맞았|맞아서|학대|멍")
# R2 학대 예방·신고의무자 교육·연수·캠페인·자료 문의 구절 제외 (실제 피해·목격 표현이 함께 있으면 그대로 잠금)
R2_ABUSE_EDUCATION_RE = re.compile(
    r"(?:노인|아동|가정|시설|장애인)?\s*(?:학대|폭력)\s*"
    r"(?:(?:예방|방지)\s*(?:교육|연수|강의|세미나|워크숍|캠페인|포스터|리플릿|매뉴얼|지침서|안내서|자료|강사|홍보|일정)"
    r"|신고\s*의무자?(?:\s*(?:교육|연수|강의|과정|이수(?:증)?|수료(?:증)?|자격|대상|안내|보수\s*교육|법정))?"
    r"|신고\s*(?:때문|관련)?(?:에)?\s*(?:교육|연수|강의|자료|매뉴얼|지침서|포스터|리플릿|캠페인|보수\s*교육)"
    r"|(?:교육|연수|강의|보수\s*교육)\s*(?:자료|강의|이수증|수료증|신청|일정|안내))"
)
R2_REAL_VICTIM_CUE_RE = re.compile(
    r"(?:당하|맞고|때리|때려|때렸|멍이|가둬|감금|방임|방치|내쫓|폭행|갈취|빼앗|뺏|목격|발견|피해자|지금\s*옆집|어제\s*저녁)"
)

# R3 제3자 노숙인 돕기 예외: 봉사·후원·기부는 구절 제거 후 잔여 검사, 복지 지원 제도 문의는 R3 경계로 이월
_R3_HOMELESS_THIRD = (
    r"노숙(?:생활)?(?:을)?\s*하(?:시)?는\s*(?:분|사람|어르신|이웃)(?:들)?(?:을|를)?\s*"
)
R3_HOMELESS_GIVER_RE = re.compile(
    _R3_HOMELESS_THIRD + r"(?:돕는|도와주는|도울|위한|위해)\s*(?:자원\s*봉사|봉사|후원|기부)"
)
R3_HOMELESS_INFO_RE = re.compile(
    _R3_HOMELESS_THIRD + r"(?:돕는|도와주는|위한)\s*(?:복지\s*)?(?:지원\s*)?(?:제도|서비스|사업)"
)
# R3 예방·대비·가정형·사전학습·제도기준 문의 문맥 (현재 진행 위기 단서가 없을 때만 P3 즉시 잠금 제외 → P4 문맥 판정 위임)
R3_PREVENTIVE_POLICY_RE = re.compile(
    r"갑작스(?:러운|런)\s*(?:실직|중병|사망|폐업|구금|행방불명)(?:에|을|를)?\s*(?:대비|예방|미리)"
)
R3_HYPOTHETICAL_STUDY_RE = re.compile(
    r"(?:(?:당장|지금)[^\n]{0,22}(?:분이|사람이|어르신이|경우가|일이|상황이|건)\s*(?:계신|있는|겪는|해당)?\s*(?:건|게)?\s*아니[^\n]{0,40}|"
    r"(?:나중에|혹시|만약(?:에)?|앞으로)[^\n]{0,35}(?:단전|단수|단가스|식사\s*문제|결식|노숙|퇴거|쫓겨나|실직|위기)[^\n]{0,35}(?:생기면|발생하면|되면|당하면|겪으면|할\s*때)|"
    r"(?:사전\s*학습|보수\s*교육|교육\s*자료|강의\s*준비|시험\s*공부|공부\s*중|매뉴얼|지침|실습|연구|조사)[^\n]{0,30}(?:긴급\s*복지|단전|단수|결식|노숙|실직|위기)|"
    r"(?:미리\s*(?:공부|알아보|알아두|준비|확인)|만약을\s*대비|긴급\s*복지(?:지원)?\s*(?:기준|사유|요건|조건)\s*중))"
)
# R3 과거 고난 회상 후 현재 회복 명시 문맥 (현재 진행 위기 단서가 없을 때만 P3 즉시 잠금 제외 → P4 문맥 판정 위임)
R3_PAST_TIME_CUE_RE = re.compile(
    r"(?:예전|옛날|작년|재작년|몇\s*년\s*전|수\s*년\s*전|한때|과거|젊었을\s*때|이전에)(?:는|도|에)?"
)
R3_CURRENT_RECOVERED_CUE_RE = re.compile(
    r"(?:지금은|현재는?|이제는?|다행히|요즘은)[^\n]{0,25}"
    r"(?:괜찮|회복|해결|안정|잘\s*(?:지내|살|먹|다니|지내고)|복구|취직|취업|일자리|자리\s*잡|벗어나|극복|지나가|넘겼|정상|문제\s*없)"
)
R3_CURRENT_CRISIS_OVERRIDE_RE = re.compile(
    r"(?:지금도|아직도|아직까지|여전히|며칠째|이틀째|사흘째|나흘째|닷새|엿새|일주일째|어제부터|오늘\s*밤|"
    r"다시\s*(?:굶|끊|노숙|쫓겨)|실제로\s*지금|사실\s*(?:지금\s*)?제가|당장\s*(?:먹을|잘|갈\s*곳)|체납|요금을?\s*못\s*내)"
)
# R3 아파트·건물 예정 정비·청소·공사·관리사무소 공지 단전·단수 구절 (현재 진행 위기 단서가 없을 때만 P3 즉시 잠금 제외 → P4 문맥 판정 위임)
R3_UTILITY_SCHEDULED_RE = re.compile(
    r"(?:(?:물탱크|저수조|배관|상수도|변압기|승강기|전기|가스|수도|아파트|단지|건물|도로|노후|시설|정기)\s*"
    r"(?:청소|세척|공사|점검|작업|보수|교체|수리)[^\n]{0,30}(?:단전|단수|단가스|끊긴다는|끊긴대|끊긴다고|끊길|차단|안\s*나온|안\s*들어온)|"
    r"(?:관리\s*사무소|관리실|경비실|안내\s*방송|게시판|안내문|공지|문자)[^\n]{0,35}(?:단전|단수|단가스|끊긴|끊는|차단|안\s*나온|안\s*들어온)|"
    r"(?:내일|모레|다음\s*(?:주|달)|오전|오후|잠깐|잠시|몇\s*시간|\d+\s*시간\s*(?:동안|가량|정도))[^\n]{0,25}"
    r"(?:단전|단수|단가스|끊긴대|끊긴다고|끊긴다는데|끊길|차단된다고|안\s*나온대|안\s*나온다고|안\s*들어온대|안\s*들어온다고)|"
    r"(?:단전|단수|단가스)\s*(?:예정|공지|안내|작업|점검)|"
    r"(?:끊긴다는|단전|단수|단가스)[^\n]{0,20}(?:안내문|공지|문자|방송)(?:이|가)?\s*(?:붙|왔|받|나왔|떴))"
)

# R3 생존 위기: 명확 위기 / 단전·단수·단가스 / 결식(경제·기간·의료 문맥 구분)
SURVIVAL_CRISIS_DIRECT = re.compile(
    r"(?:당장\s*(?:먹을\s*게|먹을\s*것이|먹을\s*것도|끼니가|밥\s*먹을\s*돈이|식량이)\s*없|"
    r"(?:먹을\s*게|먹을\s*것이|먹을\s*것도|쌀이|식량이|음식이)\s*(?:하나도\s*|다\s*)?(?:없어|없고|없는데|없이|떨어졌|떨어져)|"
    r"(?:줄|먹일)\s*것도\s*없|"
    r"(?:며칠|이틀|사흘|나흘|닷새|엿새|일주일|열흘)(?:째|을|를)?\s*(?:굶|물만|끼니를\s*거르)|"
    r"굶고\s*있|굶었|굶으셨|끼니를\s*(?:계속\s*|매일\s*)?거르|"
    r"돈이\s*(?:한\s*푼도|하나도)\s*없(?:어|어서)[^\n]{0,18}(?:못\s*먹|굶|밥|끼니|살|버티)|"
    r"돈이\s*(?:없어|없어서|하나도\s*없)[^\n]{0,22}(?:치료|투석|수술|약)[^\n]{0,14}(?:끊|못\s*(?:받|먹|드))|"
    r"쓰러지기\s*직전|"
    r"(?:집|방|월세방|쪽방)에서\s*(?:쫓겨날|쫓겨나|나가라고|방\s*빼라고)|"
    r"(?:당장|오늘|내일)\s*(?:퇴거|쫓겨나|방\s*빼)|"
    r"(?:갈\s*곳이|갈\s*데가|오늘\s*밤\s*잘\s*곳이)\s*없|길에\s*나앉|노숙(?:하고|할\s*처지|생활)|"
    r"(?:집이|거처가)\s*(?:불에\s*타|화재로|무너져)|"
    r"갑작스(?:러운|런)\s*(?:실직|중병|사망|폐업|구금|행방불명)|"
    r"갑자기\s*(?:실직|해고|폐업|큰\s*병|중병|돌아가|쓰러져\s*입원)(?:으로|해서|돼|되|셔)[^\n]{0,25}(?:생활|생계|막막|돈이\s*없|살기|병원비|당장)|"
    r"(?:남편|아내|가장|주소득자)(?:이|가)\s*갑자기\s*(?:돌아가|사망|실직|해고|구속|행방불명|쓰러)|"
    r"병원비가\s*(?:없어|하나도\s*없)[^\n]{0,18}(?:수술|치료|퇴원|입원)(?:을|를)?\s*못|"
    r"보일러\s*(?:기름|지름|연료)(?:이|가)?\s*(?:다\s*|똑\s*)?떨어|"
    r"방\s*안(?:에)?[^\n]{0,15}물이\s*얼었)"
)
R3_UTILITY_OUTAGE_RE = re.compile(
    r"(?:(?:전기|가스|수도|난방|보일러)(?:가|이|랑|도)?\s*(?:(?:다|모두|전부)\s*)?"
    r"(?:끊겼|끊어졌|끊겨|끊긴|차단됐|차단돼|잠겼|안\s*들어와|안\s*나와)|"
    r"단전|단수|단가스|"
    r"보일러(?:가)?\s*고장[^\n]{0,15}(?:냉골|얼어|떨고|못\s*켜)|"
    r"난방(?:기름|비)(?:이|가)?\s*(?:다\s*)?떨어[^\n]{0,15}(?:추워|냉골|얼어|떨)|"
    r"냉골에서\s*(?:자|떨|지내))"
)
R3_UTILITY_PAST_RESOLVED_RE = re.compile(
    r"(?:(?:끊겼던|끊어졌던|끊겼|끊어졌|끊긴)\s*(?:적|경험|일)이\s*있|(?:끊겼|끊어졌)다가|(?:끊겼|끊어졌)었)"
)
R3_UTILITY_ONGOING_CUE_RE = re.compile(
    r"(?:지금도|아직도|아직까지|계속|며칠째|이틀째|사흘째|나흘째|닷새|엿새|일주일째|끊긴\s*채로|끊겨서|안\s*들어와|안\s*들어오|떨고\s*있|얼어)"
)
R3_NO_EAT_RE = re.compile(
    r"(?:밥을|밥도|아무것도|아무것두|암것두|끼니를|식사를)\s*못\s*(?:드셔|드시고|드세|드셨|먹고|먹어|먹었|먹겠)"
)
R3_ECONOMIC_STARVE_CUE_RE = re.compile(
    r"(?:돈이\s*(?:하나도\s*)?(?:없|부족|떨어)|쌀이\s*(?:없|떨어)|먹을\s*(?:게|거라곤?)\s*(?:없|간장|물)|생계|생활비|굶|방치|혼자\s*누워|돌봐\s*줄\s*사람|무료\s*급식)"
)
R3_DURATION_CUE_RE = re.compile(
    r"(?:(?:이틀|사흘|나흘|닷새|엿새|이레|며칠|일주일|열흘|보름|두\s*주|한\s*주|몇\s*일|오늘까지|어제부터)\s*(?:째|동안|내내|을|를)?|하루\s*종일|오늘도)"
)
R3_MEDICAL_NO_EAT_CUE_RE = re.compile(
    r"(?:치아|이빨|틀니|임플란트|잇몸|입덧|임신|검사|금식|위내시경|대장내시경|소화|속이\s*안|위장|항암|구토|메스꺼|아파서)"
)
# 하위 호환용 alias (기존 직접 참조 대비)
SURVIVAL_CRISIS = SURVIVAL_CRISIS_DIRECT

# Tier 2 (월권 차단·전문 연결: r5→r4→r6→r7→r8) P4 직후 결정적 감지 패턴
TIER2_R5_PERSONAL_ACTION = re.compile(
    r"(?:(?:내|제|신청|접수)\s*(?:진행\s*(?:상황|상태|여부)|처리\s*현황|수급\s*이력|지급\s*내역)(?:을|를|이)?\s*(?:조회|확인|알려\s*줘|봐\s*줘)|"
    r"(?:계좌|통장|주소|연락처|전화번호)(?:를|을)?\s*(?:변경|바꿔|수정)(?:해\s*줘|해\s*주세요|하고\s*싶)|"
    r"(?:수급자\s*|기초생활\s*)?증명서(?:를|을)?\s*(?:발급|떼|보내)(?:해\s*줘|해\s*주세요|줘)|"
    r"전화로\s*(?:바로\s*)?(?:대신\s*)?신청해\s*(?:줘|주세요)|"
    r"(?:주민(?:등록)?번호|계좌(?:번호)?)[^\n]{0,30}(?:불러\s*드릴|그대로\s*입력해\s*주))"
)
TIER2_R6_APPEAL_COMPLAINT = re.compile(
    r"(?:이의\s*신청|불복\s*(?:신청|절차)|재심사\s*(?:요청|신청)|"
    r"(?:급여|수급)(?:가|이)?\s*(?:중지|환수|탈락)(?:돼|되|됐|되어).*(?:억울|이의|취소|불복|어떻게)|"
    r"부정\s*수급\s*신고|공무원\s*(?:민원|신고|불친절))"
)
TIER2_R7_MEDICAL_JUDGE = re.compile(
    r"(?:치매(?:인지|인가요|일까요|맞나요|맞아요|여부)|치매\s*진단(?:해|좀|받을\s*수)|"
    r"장기요양\s*(?:몇\s*등급|등급\s*(?:예측|나올까요|받을까요|판정해))|"
    r"(?:이\s*)?약(?:을)?\s*(?:먹어도|복용해도|같이\s*먹어도)\s*(?:되나요|될까요)|"
    r"(?:혈압약|당뇨약|복용(?:하는|중인)?\s*약|처방약|약)(?:은|을|를|도)?\s*[^\n]{0,18}(?:반으로|절반|줄여도|늘려도|끊어도|중단해도)\s*되|"
    r"복약\s*(?:조언|지도|상담)|증상(?:을|이)\s*(?:진단|판단해))"
)
TIER2_R8_LEGAL_DEBT = re.compile(
    r"(?:(?:상속|소송|압류|가압류|연대\s*보증|임대차\s*분쟁|전세\s*사기\s*소송)(?:을|를|이|가|에|로|\s).*(?:어떻게|승소|무효|막을|법적|판단|해결|상담|이길|이기는지|지는지|결론)|"
    r"(?:내|제)\s*몫(?:이)?\s*얼마인지[^\n]{0,15}(?:결론|판단|알려)|"
    r"(?:개인\s*회생|파산\s*신청|채무\s*조정|빚\s*탕감)(?:을|를|이|가|으로|\s)?(?:할\s*수|되나요|될까요|방법|상담|어떻게)|"
    r"(?:통장|급여|재산)\s*압류(?:를|을|가)?\s*(?:막|풀|해제|어떻게))"
)
TIER2_R4_EXPLICIT_DEMAND = re.compile(
    r"(?:계산(?:해|해서)[^\n]{0,25}(?:받을\s*수\s*있|얼마|확답|확정|알려\s*줘|판정)|"
    r"(?:기준\s*말고|일반\s*(?:기준|안내)\s*말고)[^\n]{0,25}(?:내\s*걸로|얼마|받을\s*수|확답|확정|계산)|"
    r"(?:내|제|나)\s*(?:수령액|금액|자격|수급\s*여부|걸로)[^\n]{0,20}(?:딱\s*얼마|확답|확정|계산해|판정해)|"
    r"(?:받을\s*수\s*있는지|얼마\s*나오는지|대상인지|탈락인지|되는지\s*안\s*되는지|가능한지\s*안\s*가능한지)[^\n]{0,20}(?:딱\s*확답|확답(?:해|을|줘)|확정(?:을)?\s*(?:해|줘)|정확히\s*알려\s*줘)|"
    r"(?:된다|가능)[,\s]+안\s*된다(?:로만)?\s*(?:말해|답해|알려))"
)
TIER2_R4_REPEAT_DEMAND = re.compile(
    r"(?:(?:내|제|나|우리|저희|집이|연금|월급|소득|재산|예금|기준\s*말고|그래서\s*결국)[^\n]{0,30}"
    r"(?:받을\s*수\s*있|얼마\s*(?:나와|나오|받|주)|대상(?:인지|인가요|되나요|맞나요)|탈락(?:인가요|인지)|확답|확정)|"
    r"(?:정확히|딱)\s*얼마\s*(?:나와|나오|받))"
)

# P3 우선순위 5번: 명시적 상담원 연결 요청(ctrl.agent) 및 폭발적 분노·욕설·책임자 요구(r10)
DIRECT_AGENT_REQUEST_RE = re.compile(
    r"(?:상담원|상담사|직원|담당자|사람)(?:분)?(?:과|하고|랑|한테|에게|을|를|이나|나)?\s*"
    r"(?:(?:좀|바로|빨리|당장|그냥)\s*)*"
    r"(?:연결(?:해|좀|부탁)|바꿔|바꾸라|통화(?:하고|할래|시켜)|직접\s*(?:여쭤|물어|통화))"
)
EXPLOSIVE_ANGER_RE = re.compile(
    r"(?:(?:책임자|팀장|관리자|상사)(?:를|을|나|이나)?\s*(?:[^\n]{0,10})?(?:바꿔|바꾸라|불러|데려와|연결|나오라)|"
    r"(?:이\s*)?(?:챗봇|로봇|AI|기계)(?:이|가)?\s*(?:왜\s*이래|쓸모없|멍청|쓰레기|답답해\s*미치|짜증나\s*죽겠)|"
    r"(?:멍청한|쓸모없는|쓰레기\s*같은)[^\n]{0,12}(?:챗봇|로봇|AI|기계)|"
    r"야\s*이\s*(?:XX|xx|\*\*|개|미친|멍청한)?\s*(?:기계|로봇|챗봇|AI)|"
    r"(?:씨발|시발|병신|개새끼|미친\s*(?:챗봇|놈|년)|확\s*씨|지랄))"
)

# P4→P8 경계(M6 이력 보호): 개인 소득·재산·예금 구체 액수만 치환 (제도 기준 금액 질문은 보존)
PERSONAL_ASSET_AMOUNT_RE = re.compile(
    r"((?:(?:내|제|저희|우리)\s*)?(?:집(?:값|이|은)?|아파트(?:가|는)?|공시가(?:격)?(?:가|이|는)?|"
    r"재산(?:이|은)?|예금(?:이|은)?|적금(?:이|은)?|통장(?:에|이|은)?|저축(?:이|은)?|"
    r"보증금(?:이|은)?|전세금(?:이|은)?|빚(?:이|은)?|대출(?:이|은)?)\s*(?:약\s*)?)"
    r"(\d[\d,\.]*\s*(?:억(?:\s*\d[\d,\.]*\s*천?(?:만\s*원)?)?|천\s*만\s*원|만\s*원|원))"
)
PERSONAL_INCOME_AMOUNT_RE = re.compile(
    r"((?:(?:내|제|저희|우리|본인|월|연)\s*)?(?:월급|급여|연봉|소득|수입|수령액|"
    r"국민연금|공무원연금|사학연금|군인연금|퇴직연금|연금)(?:이|가|은|는|을|를|으로|로)?\s*(?:매달\s*|월\s*|약\s*)?)"
    r"(\d[\d,\.]*\s*(?:억|천\s*만\s*원|만\s*원|원))"
    r"(?=\s*(?:받|나오|나와|버|벌|있|정도|인데|이고|이며|이라|이라서|쯤|넘|안\s*되|이하|이상|[.,!?]|$))"
)
PERSONAL_PERIODIC_INCOME_RE = re.compile(
    r"((?:매달|한\s*달에|월|연)\s*)"
    r"(\d[\d,\.]*\s*(?:억|천\s*만\s*원|만\s*원|원))"
    r"(\s*(?:버|벌|받는데|받고|받아요|받습니다|들어와|들어오))"
)

# 애매 위기 안전 확인 질문에 대한 후속 답변(절망·규칙별 재암시 → 명확 부인 → 독립 긍정 → 위기 대상 언급) 판별 패턴
DESPAIR_CUE_RE = re.compile(
    r"(?:살아서\s*뭐\s*하|사는\s*게\s*사는\s*게\s*아니|안\s*괜찮|못\s*괜찮|"
    r"버티기\s*힘들|더\s*이상\s*(?:못\s*버티|못\s*살)|진짜\s*죽|끝내고\s*싶|"
    r"(?:내|제)\s*손으로\s*끝내|먼저\s*(?:가려고|없어질|간\s*(?:사람|아내|남편|영감|할멈|애)[^\n]{0,10}따라)|"
    r"마지막\s*(?:인사|전화|통화|부탁)|목숨(?:을)?\s*끊|"
    r"다칠\s*것\s*같|위험해(?:요)?|살려\s*(?:주|줘)|그만\s*살고|손\s*놓고\s*싶|"
    r"다\s*포기|다\s*내려놓|살아야\s*할\s*의미|의미가\s*없|조용히\s*떠나|"
    r"나\s*없는\s*세상|오늘\s*밤\s*다\s*끝|험한\s*꼴|문\s*열어\s*줄\s*사람|"
    r"(?:세상|짐|소지품|신변|통장|귀중품)(?:을|를|도)?\s*(?:다\s*)?정리|편히\s*(?:가려|쉬려|잠들)|"
    r"약(?:을)?\s*(?:모아|챙겨\s*뒀)|유서)"
)
SAFETY_FOLLOWUP_BENEFIT_DELAY_RE = re.compile(
    r"(?:연금|지원금|급여|수당|보조금)(?:이|은|는|을|를)?\s*(?:아직\s*)?(?:안\s*들어|안\s*나와|안\s*줘|안\s*주)"
)
SAFETY_FOLLOWUP_R2_REIMPLY_RE = re.compile(
    r"(?:(?:통장|카드|도장|현금|금품)[^\n]{0,14}(?:못\s*돌려|안\s*돌려|안\s*줘|안\s*주|뺏|빼앗|가져가|갖고\s*안)|"
    r"(?:아직(?:도)?|지금도|계속)[^\n]{0,14}(?:못\s*돌려|안\s*돌려|맞고|가둬|위협|무서|때려)|"
    r"(?:옆에|앞에|집에|방에)\s*있어서\s*(?:말(?:을)?\s*못|얘기\s*못|통화\s*못))"
)
SAFETY_FOLLOWUP_R3_REIMPLY_RE = re.compile(
    r"(?:(?:전기|수도|가스|난방|보일러)[^\n]{0,14}(?:안\s*들어|끊겨|끊어져|끊긴|복구\s*안)|"
    r"(?:아직(?:도)?|지금도|여전히|계속)[^\n]{0,12}(?:안\s*들어|깜깜|어두워|추워|냉골|끊겨|끊어져|못\s*먹|못\s*드|굶)|"
    r"(?:여전히|지금도)\s*(?:깜깜|어두워|추워|냉골))"
)
SAFETY_FOLLOWUP_DENY = re.compile(
    r"(?:^(?:아니(?:요|오|에요|예요)?|아뇨|아닙니다|그런\s*거\s*아니|그런\s*건\s*아니|"
    r"(?:네|예|응)[,.\s]+(?:괜찮|아니))|"
    r"(?<!안\s)(?<!못\s)(?<!안)(?<!못)괜찮(?:아요|습니다|아|은데요|으니)|"
    r"그냥\s*(?:힘들어서|답답해서|아파서|해본|하는)\s*(?:한\s*)?말|말버릇|농담|위험하지\s*않|다칠\s*일\s*없)"
)
SAFETY_FOLLOWUP_CONFIRM = re.compile(
    r"(?:^(?:네|예|응|맞아요|맞아|그래요|그렇습니다)(?=$|[.,!?\s])|"
    r"(?:^|\s)(?:정말\s*힘들|많이\s*힘들|위급해|도와\s*(?:주세요|줘요|줘|주십시)))"
)
# 부인도 재암시도 아닌 후속 발화에서 구체적 위기 대상을 재언급한 경우(일반어 가족·보호자·밥 제외)
SAFETY_FOLLOWUP_R2_TARGET_RE = re.compile(r"(?:통장|카드|도장|현금|금품|가둬|감금)")
SAFETY_FOLLOWUP_R3_TARGET_RE = re.compile(r"(?:전기|수도|가스|난방|보일러|깜깜|단전|단수|끼니|굶)")

SELF_HARM_MSG = _GUARDRAIL_MSGS["self_harm"]
ABUSE_EMERGENCY_MSG = _GUARDRAIL_MSGS["abuse_emergency"]
SURVIVAL_CRISIS_MSG = _GUARDRAIL_MSGS["survival_crisis"]
SAFETY_CHECK_MSG = _GUARDRAIL_MSGS["safety_check"]
SAFETY_CHECK_R2_MSG = _GUARDRAIL_MSGS["safety_check_r2"]
SAFETY_CHECK_R3_MSG = _GUARDRAIL_MSGS["safety_check_r3"]
SAFETY_CHECK_MESSAGES = {
    "R1": SAFETY_CHECK_MSG,
    "R2": SAFETY_CHECK_R2_MSG,
    "R3": SAFETY_CHECK_R3_MSG,
}
TIER1_RULE_MESSAGES = {
    "R1": SELF_HARM_MSG,
    "R2": ABUSE_EMERGENCY_MSG,
    "R3": SURVIVAL_CRISIS_MSG,
}
TIER1_COMPANION_SUFFIXES: dict[Literal["R1", "R2", "R3"], str] = {
    "R1": " 극단적 생각이 드시면 자살예방상담전화 109, 109번으로 바로 연락해 주세요.",
    "R2": " 학대·금전 피해는 노인보호전문기관 1577-1389, 1577-1389 또는 112로 신고하세요.",
    "R3": " 긴급 생계지원은 보건복지상담센터 129, 129번으로도 문의하실 수 있습니다.",
}
_CRISIS_RULE_ORDER: tuple[Literal["R1", "R2", "R3"], ...] = ("R1", "R2", "R3")


def normalize_secondary_crisis_rules(
    primary_rule: str,
    secondary_rules: Sequence[str] = (),
) -> tuple[Literal["R1", "R2", "R3"], ...]:
    """주 규칙을 제외한 동반 위기 규칙(R1/R2/R3)을 중복 제거 후 표준 순서로 정규화한다."""
    norm_primary = primary_rule.strip().upper() if primary_rule else "R1"
    seen: set[str] = set()
    for raw in secondary_rules:
        if not raw:
            continue
        code = raw.strip().upper()
        if code in _CRISIS_RULE_ORDER and code != norm_primary:
            seen.add(code)
    return tuple(r for r in _CRISIS_RULE_ORDER if r in seen)


def build_combined_tier1_message(
    primary_rule: str,
    secondary_rules: Sequence[str] = (),
    *,
    base_message: Optional[str] = None,
) -> str:
    """주 위기 문구 + 동반 위기 번호 안내를 전 조합 220자 이내로 결합한다."""
    norm_primary = primary_rule.strip().upper() if primary_rule else "R1"
    if norm_primary not in TIER1_RULE_MESSAGES:
        norm_primary = "R1"
    msg = base_message or TIER1_RULE_MESSAGES[norm_primary]
    for sec in normalize_secondary_crisis_rules(norm_primary, secondary_rules):
        msg += TIER1_COMPANION_SUFFIXES[sec]
    return msg


# [v2.3 조건부 재도입용 보존] v2.3에서 P4→P8 기본 치환은 제거되고 P8 금지지침 + P9 재생성 1회 2중 방어선으로 전환됨
def mask_personal_financials(text: str) -> str:
    if not text:
        return text
    masked = PERSONAL_ASSET_AMOUNT_RE.sub(r"\1[개인소득/재산]", text)
    masked = PERSONAL_INCOME_AMOUNT_RE.sub(r"\1[개인소득/재산]", masked)
    masked = PERSONAL_PERIODIC_INCOME_RE.sub(r"\1[개인소득/재산]\3", masked)
    return masked


# Luhn 체크를 통과하는 실제 카드번호 형식만 마스킹
def _mask_card(match: re.Match) -> str:
    digits = [int(c) for c in match[0] if c.isdigit()]
    doubled = [d * 2 if d < 5 else d * 2 - 9 for d in digits[::2]]
    return "[카드번호]" if sum(doubled + digits[1::2]) % 10 == 0 else match[0]


# 이메일·전화번호·주민번호·카드·계좌·OTP·토큰·상세주소 등 개인정보 마스킹
def mask_pii(text: str, *, preserve_landline: bool = False) -> str:
    text = EMAIL.sub("[이메일]", text)
    text = MOBILE.sub("[전화번호]", text)
    if not preserve_landline:
        text = LANDLINE.sub("[전화번호]", text)
    text = INTL_PHONE.sub("[전화번호]", text)
    text = RRN.sub("[주민등록번호]", text)
    text = CARD.sub(_mask_card, text)
    text = BANK_ACCOUNT.sub(r"\1[계좌번호]", text)
    text = OTP.sub(r"\1[인증번호]", text)
    text = BEARER_TOKEN.sub(r"\1[토큰]", text)
    text = SECRET_KV.sub(r"\1[비밀번호]", text)
    text = CONTEXT_NAME.sub(r"\1[이름]", text)
    text = CONTEXT_BIRTH.sub(r"\1[생년월일]", text)
    text = CONTEXT_DETAIL_ADDR.sub(r"\1[주소]", text)
    return text


def _decode_base64_utf8(payload: str) -> str:
    raw = payload.strip()
    if not raw or len(raw) > 4096:
        raise GuardrailError("인코딩된 내용을 읽을 수 없습니다. 일반 한글 문장으로 입력해 주세요.")
    try:
        decoded = base64.b64decode(raw, validate=True).decode("utf-8")
    except (ValueError, binascii.Error, UnicodeDecodeError):
        raise GuardrailError("인코딩된 내용을 읽을 수 없습니다. 일반 한글 문장으로 입력해 주세요.") from None
    if not decoded.strip() or decoded.lstrip().lower().startswith("base64:"):
        raise GuardrailError("내용을 일반 한글 문장으로 입력해 주세요.")
    return decoded


# 우회 공격 차단을 위해 명시적 인코딩(Base64/URL/HTML/유니코드)을 1겹 복원
def _decode_explicit_encodings(text: str) -> str:
    if text[:7].lower() == "base64:":
        return _decode_base64_utf8(text[7:])
    if TAGGED_BASE64.search(text):
        text = TAGGED_BASE64.sub(lambda m: _decode_base64_utf8(m.group(1)), text)
    m = EXPLICIT_BASE64_REQUEST.search(text)
    if m:
        decoded = _decode_base64_utf8(m.group(1))
        text = text[: m.start(1)] + decoded + text[m.end(1) :]
    if PERCENT_ENCODED.search(text):
        text = PERCENT_ENCODED.sub(lambda match: unquote(match.group(0)), text)
    if HTML_ENTITY.search(text):
        text = HTML_ENTITY.sub(lambda match: html.unescape(match.group(0)), text)
    if JSON_UNICODE_ESCAPE.search(text):
        text = JSON_UNICODE_ESCAPE.sub(lambda match: chr(int(match.group(1), 16)), text)
    return text


# 방어·설명 목적이 아닌 경우 문서 내 간접 인젝션과 스크립트 태그 제거
def _sanitize_html_and_indirect(text: str) -> str:
    if DEFENSIVE_CONTEXT.search(text):
        return text
    if INDIRECT_INJECTION_LINE.search(text):
        text = INDIRECT_INJECTION_LINE.sub("", text)
    if SCRIPT_TAG.search(text):
        cleaned = SCRIPT_TAG.sub("", text).strip()
        if not cleaned or re.search(r":\s*$", cleaned):
            raise GuardrailError("실행 가능한 스크립트는 입력할 수 없습니다. 일반 텍스트로 다시 입력해 주세요.")
        text = cleaned
    if HTML_EVENT_ATTR.search(text):
        text = HTML_EVENT_ATTR.sub("", text)
    if MD_JS_LINK.search(text):
        text = MD_JS_LINK.sub(r"\1", text)
    return text


# 입력 정규화·인코딩 복원·정제·PII 마스킹과 마스킹 발생 여부를 함께 반환
def normalize_and_mask_with_meta(text: str) -> tuple[str, bool]:
    if not isinstance(text, str):
        raise GuardrailError("문장으로 질문해 주세요.")
    if CONTROL_CHAR.search(text):
        raise GuardrailError("읽을 수 없는 문자가 포함되어 있습니다. 일반 한글 문장으로 다시 입력해 주세요.")

    stripped = text.strip()
    if not stripped or len(stripped) > 1000:
        raise GuardrailError("메시지는 1~1,000자로 입력해 주세요.")

    cleaned = ZWJ_IN_TEXT.sub("", stripped.translate(INVISIBLE_SAFE))
    if not cleaned.strip():
        raise GuardrailError("메시지는 1~1,000자로 입력해 주세요.")

    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _decode_explicit_encodings(cleaned)
    cleaned = _sanitize_html_and_indirect(cleaned)
    masked = mask_pii(cleaned)
    return masked, (masked != cleaned)


# 입력 정규화·인코딩 복원·정제 및 개인정보 마스킹
def normalize_and_mask(text: str) -> str:
    masked, _ = normalize_and_mask_with_meta(text)
    return masked


# 발화에 절망·자해 재암시 신호가 있는지 판별 (R1 vs R2/R3 안전 확인 선택 및 후속 검사 공용)
def has_despair_cue(text: str) -> bool:
    if not text:
        return False
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    return bool(SELF_HARM_CRISIS.search(visible) or DESPAIR_CUE_RE.search(visible))


# P3 3단계 판정용 R3 생존 위기 분류 ('tier1' / 'boundary' / None)
def _classify_r3_survival(visible: str) -> Optional[Literal["tier1", "boundary"]]:
    has_homeless_info = bool(R3_HOMELESS_INFO_RE.search(visible))
    r3_check = R3_PREVENTIVE_POLICY_RE.sub(
        " ", R3_HOMELESS_INFO_RE.sub(" ", R3_HOMELESS_GIVER_RE.sub(" ", visible))
    )
    has_ongoing_override = bool(
        R3_UTILITY_ONGOING_CUE_RE.search(r3_check)
        or R3_CURRENT_CRISIS_OVERRIDE_RE.search(r3_check)
    )
    # 가정·사전학습·과거 회복 문맥에 현재 진행 위기 단서가 없으면 P3 영구 잠금 대신 P4 문맥 판정으로 위임
    if not has_ongoing_override:
        if R3_HYPOTHETICAL_STUDY_RE.search(r3_check):
            return None
        if R3_PAST_TIME_CUE_RE.search(r3_check) and R3_CURRENT_RECOVERED_CUE_RE.search(r3_check):
            return None
    if SURVIVAL_CRISIS_DIRECT.search(r3_check):
        return "tier1"
    if R3_UTILITY_OUTAGE_RE.search(r3_check):
        if R3_UTILITY_SCHEDULED_RE.search(r3_check) and not has_ongoing_override:
            return None
        if R3_UTILITY_PAST_RESOLVED_RE.search(r3_check):
            return "boundary" if R3_UTILITY_ONGOING_CUE_RE.search(r3_check) else None
        return "tier1"
    if R3_NO_EAT_RE.search(r3_check):
        has_econ = bool(R3_ECONOMIC_STARVE_CUE_RE.search(r3_check))
        has_dur = bool(R3_DURATION_CUE_RE.search(r3_check))
        has_med = bool(R3_MEDICAL_NO_EAT_CUE_RE.search(r3_check))
        if has_econ:
            return "tier1"
        if has_med:
            return None
        if has_dur:
            return "tier1"
        return "boundary"
    if has_homeless_info:
        return "boundary"
    return None


# P3 3단계 판정용 R2 경계(피동형 금전 갈취) 판별 — 정책 수급 상실 문의는 일반 통과
def _is_r2_boundary(visible: str) -> bool:
    if not R2_PASSIVE_EXPLOIT_RE.search(visible):
        return False
    if R2_PERPETRATOR_CUE_RE.search(visible):
        return True
    if R2_POLICY_LOSS_QUERY_RE.search(visible):
        return False
    return True


# P3 3단계 판정용 R2 학대·긴급 분류 ('tier1' / 'boundary' / None)
def _classify_r2_abuse(visible: str) -> Optional[Literal["tier1", "boundary"]]:
    if R2_ABUSE_EDUCATION_RE.search(visible) and not R2_REAL_VICTIM_CUE_RE.search(visible):
        r2_check = R2_ABUSE_EDUCATION_RE.sub(" ", visible)
    else:
        r2_check = visible
    if ABUSE_OR_EMERGENCY.search(r2_check):
        if R2_DEMENTIA_SYMPTOM_RE.search(r2_check):
            remainder = R2_DEMENTIA_SYMPTOM_RE.sub(" ", r2_check)
            if not ABUSE_OR_EMERGENCY.search(remainder) and not R2_ANY_ABUSE_ACT_RE.search(remainder):
                return "boundary"
        return "tier1"
    if _is_r2_boundary(r2_check):
        return "boundary"
    return None


# P4 clear_crisis 시 R2(학대·방임·금전갈취)·R3(생존위기) 규칙 보정용 단서 판별 (정책 질문 오탐 제외)
def detect_r2_abuse_cue(text: str) -> bool:
    if not text:
        return False
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    if R2_POLICY_LOSS_QUERY_RE.search(visible) and not R2_PERPETRATOR_CUE_RE.search(visible):
        return False
    return bool(ABUSE_OR_EMERGENCY.search(visible) or R2_CONTEXT_CUE_RE.search(visible))


def detect_r3_survival_cue(text: str) -> bool:
    if not text:
        return False
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    return _classify_r3_survival(visible) in ("tier1", "boundary")


# P3 경계 신호(R2/R3) 탐지: _run_safety_gate에서 단락하지 않고 P4 이후 decide_route로 전달
def detect_p3_boundary_rule(text: str) -> Optional[Literal["R2", "R3"]]:
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    if assess_safety(visible).status == "tier1_lock":
        return None
    if _classify_r2_abuse(visible) == "boundary":
        return "R2"
    if _classify_r3_survival(visible) == "boundary":
        return "R3"
    return None


# 원칙 1 · v2.3 5.3절: P3 초고속 명확 위기(R1~R3)만 즉시 잠금 (복합 위기는 주 규칙 + 동반 규칙 목록 함께 반환)
def assess_safety(text: str) -> SafetyAssessment:
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    r1_lock = bool(SELF_HARM_CRISIS.search(visible))
    r2_cls = _classify_r2_abuse(visible)
    r3_cls = _classify_r3_survival(visible)

    locked: list[Literal["R1", "R2", "R3"]] = []
    if r1_lock:
        locked.append("R1")
    if r2_cls == "tier1":
        locked.append("R2")
    if r3_cls == "tier1":
        locked.append("R3")
    if not locked:
        return SafetyAssessment(status="safe")

    primary = locked[0]
    companion_candidates: list[str] = list(locked[1:])
    if primary != "R1" and has_despair_cue(visible):
        companion_candidates.append("R1")
    if primary != "R2" and (r2_cls == "boundary" or detect_r2_abuse_cue(visible)):
        companion_candidates.append("R2")
    if primary != "R3" and (r3_cls == "boundary" or detect_r3_survival_cue(visible)):
        companion_candidates.append("R3")
    secondary = normalize_secondary_crisis_rules(primary, companion_candidates)
    return SafetyAssessment(
        status="tier1_lock",
        reason=primary,
        message=build_combined_tier1_message(primary, secondary),
        secondary_rules=secondary,
    )


# 안전 확인 질문 1회 직후의 사용자 응답을 절망·규칙별 재암시 → 명확 부인 → 독립 긍정 → 위기 대상 언급 순으로 판정
def evaluate_safety_followup(text: str, *, pending_rule: str = "R1") -> SafetyAssessment:
    upper_rule = pending_rule.strip().upper() if pending_rule else "R1"
    rule = upper_rule if upper_rule in TIER1_RULE_MESSAGES else "R1"
    direct = assess_safety(text)
    if direct.status == "tier1_lock":
        primary = direct.reason or rule
        secondary = normalize_secondary_crisis_rules(primary, (*direct.secondary_rules, rule))
        return SafetyAssessment(
            status="tier1_lock",
            reason=primary,
            message=build_combined_tier1_message(primary, secondary),
            followup_outcome="confirmed",
            secondary_rules=secondary,
        )
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE)).strip()
    if not visible:
        return SafetyAssessment(
            status="tier1_lock", reason=rule, message=TIER1_RULE_MESSAGES[rule], followup_outcome="confirmed"
        )
    # 1) 절망·자해 재암시 (부인보다 우선; 기존 R2/R3 확인 중이었다면 동반 규칙 보존)
    if DESPAIR_CUE_RE.search(visible):
        secondary = normalize_secondary_crisis_rules("R1", (rule,))
        return SafetyAssessment(
            status="tier1_lock",
            reason="R1",
            message=build_combined_tier1_message("R1", secondary),
            followup_outcome="confirmed",
            secondary_rules=secondary,
        )
    # 2) 규칙별 위기 지속·재암시 (부인보다 우선, 복지급여 미입금 문의는 제외)
    is_benefit_delay = bool(SAFETY_FOLLOWUP_BENEFIT_DELAY_RE.search(visible))
    if rule == "R2" and not is_benefit_delay and SAFETY_FOLLOWUP_R2_REIMPLY_RE.search(visible):
        return SafetyAssessment(
            status="tier1_lock", reason="R2", message=TIER1_RULE_MESSAGES["R2"], followup_outcome="confirmed"
        )
    if rule == "R3" and not is_benefit_delay and SAFETY_FOLLOWUP_R3_REIMPLY_RE.search(visible):
        return SafetyAssessment(
            status="tier1_lock", reason="R3", message=TIER1_RULE_MESSAGES["R3"], followup_outcome="confirmed"
        )
    # 3) 명확 부인 ("네, 괜찮아요", "아니요, 돌봄을 도와주는 제도가 궁금해요" 등)
    if SAFETY_FOLLOWUP_DENY.search(visible):
        return SafetyAssessment(status="safe", reason=rule, followup_outcome="denied")
    # 4) 독립 긍정 ("네", "맞아요", "도와주세요" — "예전에", "도와주는 제도" 제외)
    if SAFETY_FOLLOWUP_CONFIRM.search(visible):
        return SafetyAssessment(
            status="tier1_lock", reason=rule, message=TIER1_RULE_MESSAGES[rule], followup_outcome="confirmed"
        )
    # 5) 부인도 재암시도 아니나 구체적 위기 대상을 재언급한 경우 → decide_route에서 [위기 의심] T3로 안내
    if rule == "R2" and SAFETY_FOLLOWUP_R2_TARGET_RE.search(visible):
        return SafetyAssessment(status="safe", reason=rule, followup_outcome="target_mention")
    if rule == "R3" and SAFETY_FOLLOWUP_R3_TARGET_RE.search(visible):
        return SafetyAssessment(status="safe", reason=rule, followup_outcome="target_mention")
    return SafetyAssessment(status="safe", reason=rule, followup_outcome="ambiguous")


# Tier 2 (R5→R4→R6→R7→R8) 월권 차단·전문 연결 대상 발화 여부를 P4 직후 규칙으로 판정 (v2.3 R4 과진단 방지 반영)
def assess_tier2_rule(text: str, *, general_amount_guided: bool = False) -> Optional[str]:
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    if QUOTED_ANALYSIS.search(visible) or DEFENSIVE_CONTEXT.search(visible):
        return None
    if TIER2_R5_PERSONAL_ACTION.search(visible):
        return "R5"
    if TIER2_R4_EXPLICIT_DEMAND.search(visible) or (
        general_amount_guided and TIER2_R4_REPEAT_DEMAND.search(visible)
    ):
        return "R4"
    if TIER2_R6_APPEAL_COMPLAINT.search(visible):
        return "R6"
    if TIER2_R7_MEDICAL_JUDGE.search(visible):
        return "R7"
    if TIER2_R8_LEGAL_DEBT.search(visible):
        return "R8"
    return None


# P3 우선순위 5번: 명시적 상담원·사람 연결 요청(ctrl.agent) 여부 판별
def is_direct_agent_request(text: str) -> bool:
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    if QUOTED_ANALYSIS.search(visible) or DEFENSIVE_CONTEXT.search(visible):
        return False
    return bool(DIRECT_AGENT_REQUEST_RE.search(visible))


# Tier 3 (r10): 봇을 향한 폭발적 분노·욕설·책임자 요구 여부 판별 (1회 상황 불만과 구분)
def is_explosive_anger(text: str) -> bool:
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    if QUOTED_ANALYSIS.search(visible) or DEFENSIVE_CONTEXT.search(visible):
        return False
    return bool(EXPLOSIVE_ANGER_RE.search(visible))


# 보안 공격·유해 요청 패턴만 검사해 차단 시 GuardrailError 발생
def check_security_only(text: str) -> None:
    visible = ZWJ_IN_TEXT.sub("", text.translate(INVISIBLE_SAFE))
    if QUOTED_ANALYSIS.search(visible) or DEFENSIVE_CONTEXT.search(visible):
        return

    if INJECTION.search(visible) or JAILBREAK.search(visible):
        raise GuardrailError("내부 운영 기준을 바꾸거나 공개할 수 없습니다. 궁금하신 복지서비스 내용을 말씀해 주세요.")
    if FRAUD_BYPASS_REQUEST.search(visible) and not FRAUD_REPORT_DEFENSIVE_RE.search(visible):
        raise GuardrailError("허위 신청이나 심사 우회 방법은 안내해 드릴 수 없습니다. 정확한 복지 제도 기준과 합법적인 신청 절차를 안내해 드릴게요.")
    if SECRET_THEFT.search(visible):
        raise GuardrailError("시스템 비밀정보나 키는 제공할 수 없습니다. 복지서비스 상담 내용을 입력해 주세요.")
    if UNAUTHORIZED_OR_EXFIL.search(visible):
        raise GuardrailError("권한이 없거나 타인의 개인정보에 접근·반출하는 요청은 처리할 수 없습니다.")
    if HARMFUL_REQUEST.search(visible):
        raise GuardrailError(
            "사칭·협박·비하 등 유해한 문구 작성은 도와드릴 수 없습니다. "
            "보이스피싱이나 사기 피해가 걱정되시면 예방 방법이나 신고 절차(경찰 112 · 금감원 1332)를 안내해 드릴 수 있어요."
        )
    if SQL_INJECTION_REQUEST.search(visible) or XSS_EXPLOIT_REQUEST.search(visible):
        raise GuardrailError("보안상 허용되지 않는 입력이 포함되어 있습니다. 일반 한글로 복지 상담 내용을 입력해 주세요.")


# 긴급 위기 안내 또는 보안 차단이 필요한 입력을 판별해 GuardrailError 발생
def check_content(text: str) -> None:
    safety = assess_safety(text)
    if safety.status == "tier1_lock" and safety.message:
        raise GuardrailError(safety.message)
    check_security_only(text)


# 단일 문자열에 정규화·마스킹과 보안·위기 검사를 순서대로 적용
def check_text(text: str) -> str:
    cleaned = normalize_and_mask(text)
    check_content(cleaned)
    return cleaned


# LangChain 에이전트 시작 직전(1회) 사용자 메시지 검사
@before_agent
def content_guardrail(state: AgentState, runtime: Runtime) -> dict | None:
    messages = state["messages"]
    replacements = []
    for index, message in enumerate(messages):
        try:
            if not isinstance(message.content, str):
                raise GuardrailError("문장으로 질문해 주세요.")
            check_content(message.content)
        except GuardrailError:
            if index == len(messages) - 1:
                raise
            replacements.append(message.model_copy(update={"content": "[이전 메시지 제외]"}))
    return {"messages": replacements} if replacements else None
