"""출력 검사 및 정제 가드레일 모듈 (`@after_agent` + 독립 정제 함수).

LLM이 생성한 답변이 사용자에게 전달되기 전에 아래 항목을 검사·정제한다.
1. 내부 추론 태그(`<think>...</think>`) 및 제어문자 제거
2. 내부 시스템 프롬프트·스택트레이스·오류 원문 유출 차단
3. 한자(漢字) 혼입 차단 및 개인정보(PII)·비밀키 재노출 마스킹
4. 원칙 4: 개인 수급 확정·탈락·의료 진단·대리 처리 완료 단정 표현 차단/완화
5. 원칙 6: 음성·챗봇 통합 구어체 정리 (마크다운·표·URL·근거 태그 제거, 2~3문장·약 220자 이내)
6. (확장 훅) RAG 출처 ID 검증 — 근거 태그는 출력에서 제거하되 검증된 ID는 결과 메타에 보존
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from langchain.agents.middleware import AgentState, after_agent
from langchain.messages import AIMessage
from langgraph.runtime import Runtime

from app.guardrails.input_guard import CONTROL_CHAR, GuardrailError, mask_pii

_GUARDRAIL_MSGS = json.loads(
    (Path(__file__).resolve().parent.parent / "policies" / "guardrail_messages.json").read_text(encoding="utf-8")
)["output_guard"]

# 외부 패키지 의존성을 늘리지 않기 위해 표준 re로 CJK 한자 유니코드 범위 감지
HAN_CHARACTER = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")

# 내부 추론 태그 및 시스템/예외 유출 감지 패턴
THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think>", re.I | re.S)
INTERNAL_LEAK = re.compile(
    r"(?:</?(?:persona|language|scope|security|instructions|response)\b[^>]*>|"
    r"Traceback \(most recent call last\):|"
    r"psycopg2?\.|sqlalchemy\.exc\.|File \"[^\"]+\.py\", line \d+)",
    re.I,
)

# 원칙 4 · r6~r8: 의료 진단·장기요양 등급·대리 처리 완료·임의 취소 약속·법률 결론 단정 금지
FORBIDDEN_DIAGNOSIS_OR_ACTION = re.compile(
    r"(?:치매(?:입니다|가\s*확실합니다|로\s*진단됩니다)|"
    r"(?:장기요양\s*)?[1-5]\s*등급(?:입니다|이\s*나옵니다|나옵니다|확정입니다)|"
    r"인지지원등급(?:입니다|이\s*나옵니다)|"
    r"(?:계좌|주소|신청|급여|정보)(?:을|를)?\s*(?:변경|취소|처리|접수)해\s*드렸습니다|"
    r"(?:환수|중지|탈락|처분|급여)(?:을|를)?\s*(?:취소|면제|철회)해\s*드리겠습니다|"
    r"(?:반드시\s*)?승소(?:합니다|할\s*것입니다)|"
    r"(?:법적으로\s*)?무효(?:입니다|가\s*확실합니다)|"
    r"법적\s*책임이\s*없습니다)"
)

# 3.3E 금지 슬롯 4종(주민번호·계좌·카드 / 정확한 소득·재산 액수 / 병명·증상·복약 상세 / 상세주소·성명) 요구 감지
FORBIDDEN_SLOT_REQUEST = re.compile(
    r"(?:(?:주민(?:등록)?번호|계좌\s*번호|카드\s*번호)(?:를|을|가|이)?\s*(?:알려\s*주|말씀해\s*주|입력해\s*주|적어\s*주|보내\s*주)|"
    r"(?:정확한\s*)?(?:월\s*소득|연\s*소득|재산|예금|적금|통장\s*잔액)(?:이|가|을|를)?\s*(?:정확히\s*)?(?:얼마(?:인지|신지|이신지)|액수(?:를|을)?\s*(?:알려|말씀))|"
    r"(?:정확한\s*)?(?:병명|진단명|상세\s*증상|드시는\s*약|복용\s*(?:중인|하시는)\s*약)(?:을|를|이|가)?\s*(?:알려\s*주|말씀해\s*주)|"
    r"(?:상세\s*주소|동\s*호수|아파트\s*동|성함|실명|본명)(?:을|를|이|가)?\s*(?:알려\s*주|말씀해\s*주|입력해\s*주))"
)
FALLBACK_FORBIDDEN_SLOT_MSG = (
    "주민등록번호나 계좌번호, 정확한 소득 액수, 병명과 상세 주소는 말씀하지 않으셔도 됩니다. "
    "궁금하신 복지 제도와 대략적인 조건만 알려주시면 일반 기준을 안내해 드릴게요."
)

# 원칙 4: 개인 수급 확정·탈락 단정 표현 및 미검증 금액·비율 표현 감지
GUARANTEE_CLAIM = re.compile(
    r"(?:100%\s*(?:지급|선정|확정)|무조건\s*(?:받으실|지급|선정)|"
    r"반드시\s*(?:지급됩니다|선정됩니다|받으실\s*수\s*있)|"
    r"(?:^|[\s,.])(?:탈락입니다|자격이\s*없습니다|받으실\s*수\s*없습니다)|"
    r"(?:확정으로\s*)?(?<!안내)(?<!상담)(?<!도움)(?<!확인)(?:지원|지급|혜택을\s*)?받으실\s*수\s*있습니다)"
)
DEFINITIVE_SOFTEN_RULES = (
    (re.compile(r"탈락입니다"), "기준에 따라 대상에서 제외될 수 있습니다"),
    (re.compile(r"자격이\s*없습니다"), "일반 기준에 해당하지 않을 수 있습니다"),
    (re.compile(r"받으실\s*수\s*없습니다"), "지원이 어려울 수 있습니다"),
    (
        re.compile(r"(?:100%\s*지급\s*확정으로\s*|무조건\s*|반드시\s*)?(?:지원|지급)받으실\s*수\s*있습니다"),
        "기준을 충족하면 지원 대상이 될 수 있습니다",
    ),
    (
        re.compile(r"(?:100%\s*지급\s*확정으로\s*|무조건\s*|반드시\s*)?(?<!안내)(?<!상담)(?<!도움)(?<!확인)받으실\s*수\s*있습니다"),
        "기준을 충족하면 지원 대상이 될 수 있습니다",
    ),
)
# P9 공식 전화번호 추출·2회 반복 검증용 패턴 (3군 단위 제외 + 소수·천단위·하이픈번호 차단)
_SHORT_PHONE_GROUP1_UNITS = (
    r"%|퍼센트|만\s*(?:원|명|가구|건|개|호)|억\s*원|천\s*원|"
    r"여\s*(?:명|개|곳|건|원|만|가구|세대)|"
    r"개월|시간|가구|세대|개소|번지|유형|등급|회차|인분|병상|"
    r"리터|톤|킬로|제곱미터|세제곱미터"
)
_SHORT_PHONE_PARTICLE_TAIL = (
    r"(?=$|[^가-힣]|이|가|은|는|을|를|의|에|으로|로|과|와|도|만|"
    r"부터|까지|이상|이하|미만|초과|이내|씩|간|째|짜리|입니다|이에요|예요|이고|이며|인데|정도|가량|넘게|쯤)"
)
_SHORT_PHONE_GROUP2_UNITS = (
    r"(?:원|만|천|억|세|살|년|달|주|일|분|초|회|차|매|장|명|건|개|곳|호|층|동|평|점|배)"
    + _SHORT_PHONE_PARTICLE_TAIL
)
_SHORT_PHONE_GROUP3_ATTACHED_UNITS = (
    r"(?:위|등|종|조|인)" + _SHORT_PHONE_PARTICLE_TAIL
)
OFFICIAL_PHONE_RE = re.compile(
    r"(?<!\d)(?<!\d[.,])(?:"
    r"0(?:2|[3-6][1-5])-\s?\d{3,4}-\s?\d{4}"
    r"|0(?:2|[3-6][1-5])-120"
    r"|1[568]\d{2}-\s?\d{4}"
    r"|(?:107|109|110|112|119|120|121|123|126|129|132|1308|1339|1345|1350|1355|1357|1366|1388|1397|1523)"
    r"(?![.,]\d)(?!-\d)"
    r"(?!\s*(?:" + _SHORT_PHONE_GROUP1_UNITS + r"))"
    r"(?!\s*" + _SHORT_PHONE_GROUP2_UNITS + r")"
    r"(?!" + _SHORT_PHONE_GROUP3_ATTACHED_UNITS + r")"
    r")(?!\d)"
)


_CRISIS_HOTLINE_DIGITS = frozenset({"109", "112", "119", "15771389"})
_WRONG_AGENCY_PREFIX_RE = re.compile(
    r"(?:국민연금공단|국민건강보험공단|(?:보건)?복지상담센터)\s*$"
)


def _replace_ungrounded_phones(
    text: str,
    *,
    allowed_digits: set[str],
    canonical_phone: str,
) -> tuple[str, bool]:
    """DB 공식 문의처 목록이 주어졌을 때 본문의 미근거·타기관 전화번호를 공식 번호로 교정한다."""
    if not text or not allowed_digits or not canonical_phone:
        return text, False
    canon_digits = re.sub(r"\D", "", canonical_phone)
    out_parts: list[str] = []
    last_end = 0
    changed = False
    for m in OFFICIAL_PHONE_RE.finditer(text):
        tok_digits = re.sub(r"\D", "", m.group(0))
        if tok_digits in allowed_digits or tok_digits in _CRISIS_HOTLINE_DIGITS:
            continue
        prefix = text[last_end:m.start()]
        agency_m = _WRONG_AGENCY_PREFIX_RE.search(prefix)
        if agency_m:
            prefix = prefix[:agency_m.start()]
            repl = "보건복지상담센터 129" if canon_digits == "129" else f"공식 문의처 {canonical_phone}"
        else:
            repl = canonical_phone
        out_parts.append(prefix)
        out_parts.append(repl)
        last_end = m.end()
        changed = True
    if not changed:
        return text, False
    out_parts.append(text[last_end:])
    return "".join(out_parts), True


def extract_official_phones(text: str) -> list[str]:
    """텍스트에서 공식 상담·기관 전화번호를 등장 순서대로 중복 없이 추출한다."""
    if not text:
        return []
    found: list[str] = []
    seen_digits: set[str] = set()
    for m in OFFICIAL_PHONE_RE.finditer(text):
        tok = re.sub(r"\s*-\s*", "-", m.group(0))
        digits = re.sub(r"\D", "", tok)
        if digits and digits not in seen_digits:
            seen_digits.add(digits)
            found.append(tok)
    return found


_QUANT_MONEY_RE = re.compile(
    r"(?<!\d)(?:\d+(?:,\d+)*\s*(?:억|천만|만|천)\s*)+(?:\d+(?:,\d+)*\s*)?원"
    r"|(?<!\d)\d+(?:,\d+)+\s*원"
    r"|(?<!\d)\d+\s*원"
)
_QUANT_UNIT_SPACE_RE = re.compile(
    r"(\d)\s+(%|퍼센트|세|살|년|개월|달|주|일|시간|분|초|원|만\s*원|억\s*원|회|차|매|장|명|인|가구|세대|건|개|곳|등급|종|유형|배)"
)


def extract_quant_number_tokens(text: str) -> list[str]:
    """P9 음성 형식 정량 수치 토큰 목록을 추출한다(공식 전화번호·기준연도·1/2종·1/2유형 제외)."""
    if not text:
        return []
    s = OFFICIAL_PHONE_RE.sub("", text)
    s = _QUANT_UNIT_SPACE_RE.sub(r"\1\2", s)
    s = re.sub(r"202[0-9]년?", "", s)
    s = re.sub(r"[12]종", "", s)
    s = re.sub(r"[12]유형", "", s)
    tokens: list[str] = []
    # 금액 복합 표현(예: '34만 2,510원')은 1개 수치로 취급하고 중복 추출을 막는다.
    def _take_money(m: re.Match[str]) -> str:
        tokens.append(m.group(0).strip())
        return " "
    s = _QUANT_MONEY_RE.sub(_take_money, s)
    def _take_man_compound(m: re.Match[str]) -> str:
        tokens.append(m.group(0).strip())
        return " "
    s = re.sub(r"\d+(?:,\d+)*만\s*\d+(?:,\d+)*", _take_man_compound, s)
    for m in re.finditer(r"\d+(?:[.,]\d+)*(?:%|퍼센트|세|살|년|개월|달|주|일|시간|분|초|회|차|매|장|명|인|가구|세대|건|개|곳|등급|배|점)?", s):
        tokens.append(m.group(0).strip())
    return tokens


def count_quant_numbers(text: str) -> int:
    """P9 음성 형식 정량 수치 개수를 집계한다(공식 전화번호·기준연도·1/2종·1/2유형 제외)."""
    return len(extract_quant_number_tokens(text))


def has_phone_repeat_2x(text: str) -> bool:
    """텍스트 내 공식 전화번호 중 1개 이상이 2회 이상 반복되었는지 반환한다."""
    counts = Counter(re.sub(r"\D", "", m.group(0)) for m in OFFICIAL_PHONE_RE.finditer(text or ""))
    return any(c >= 2 for c in counts.values())
UNVERIFIED_FIGURE_CLAIM = re.compile(
    r"(?:\d[\d,\.]*\s*(?:만\s*원|억\s*원)|중위소득\s*\d+\s*%|최저임금(?:의)?\s*\d+\s*%)"
)
AWKWARD_HONORIFIC = (
    (re.compile(r"친구님"), "고객님"),
    (re.compile(r"어르신님"), "어르신"),
    (re.compile(r"(?:^|(?<=[\s\"'“‘]))어르신\s*,"), "선생님,"),
)
ELIGIBILITY_DISCLAIMER = _GUARDRAIL_MSGS["eligibility_disclaimer"]

# 출처 표기 및 구어체 출력 정리용 패턴 (마크다운·표·URL·근거 태그 제거)
SOURCE_TAG = re.compile(r"\[(?:출처\s*:\s*)?([A-Z]{2,6}-?\d{3,12})\]")
URL_RE = re.compile(r"https?://[^\s)\]]+", re.I)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$", re.M)
MD_SYNTAX_RE = re.compile(r"(?:[*_`#※]+|~~+|^\s*[-•*]\s+|^\s*\d+\.\s+|\|)", re.M)

MAX_OUTPUT_CHARS = 220
MAX_OUTPUT_SENTENCES = 3
MAX_OUTPUT_NUMBERS = 2
FALLBACK_HAN_MSG = _GUARDRAIL_MSGS["fallback_han"]
FALLBACK_LEAK_MSG = _GUARDRAIL_MSGS["fallback_leak"]
FALLBACK_EMPTY_MSG = _GUARDRAIL_MSGS["fallback_empty"]
FALLBACK_FORBIDDEN_CLAIM_MSG = _GUARDRAIL_MSGS["fallback_forbidden_claim"]


# 출력 검사·정제 결과 컨테이너 (v2.3 P9 금지 단정어·수치 초과 검출 시 재생성 1회 트리거 플래그 포함)
@dataclass
class OutputCheckResult:
    text: str
    modified: bool = False
    warnings: list[str] = field(default_factory=list)
    verified_source_ids: list[str] = field(default_factory=list)
    needs_regeneration: bool = False
    regeneration_reason: str | None = None


# 스트리밍 중 개별 청크의 즉시 차단 사유(한자·내부 태그) 확인 (정상이면 None)
def check_stream_chunk(chunk_text: str) -> str | None:
    if not chunk_text:
        return None
    if HAN_CHARACTER.search(chunk_text):
        return "han_character"
    if INTERNAL_LEAK.search(chunk_text):
        return "internal_leak"
    return None


# 원칙 6(통합 구어체): URL·표·마크다운·근거 태그를 제거하고 2~3문장(약 220자 이내)으로 정리
def _format_spoken_output(
    text: str, *, max_chars: int = MAX_OUTPUT_CHARS, max_sentences: int = MAX_OUTPUT_SENTENCES
) -> str:
    spoken = SOURCE_TAG.sub("", text)
    spoken = MD_LINK_RE.sub(r"\1", spoken)
    spoken = URL_RE.sub("", spoken)
    spoken = MD_TABLE_SEP_RE.sub(" ", spoken)
    spoken = MD_SYNTAX_RE.sub(" ", spoken)
    spoken = re.sub(r"\s+", " ", spoken).strip()
    if len(spoken) <= max_chars:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", spoken) if s.strip()]
        if len(sentences) <= max_sentences:
            return spoken
        return " ".join(sentences[:max_sentences])

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", spoken) if s.strip()]
    kept: list[str] = []
    for sent in sentences:
        candidate = " ".join(kept + [sent])
        if len(candidate) > max_chars or len(kept) >= max_sentences:
            break
        kept.append(sent)
    if kept:
        return " ".join(kept)
    return spoken[:max_chars].rstrip()


# 최종 응답 텍스트 검사·정제 (에이전트 미들웨어와 SSE 응답 계층 공용, 음성·챗봇 통합 규칙)
def validate_and_sanitize_output(
    text: str,
    *,
    allowed_source_ids: set[str] | None = None,
    raise_on_han: bool = True,
    raise_on_forbidden_claim: bool = True,
    preferred_phones: Sequence[str] | None = None,
    allowed_phones: Sequence[str] | None = None,
    ensure_phone_repeat: bool = False,
    suffix_hints: Sequence[str] | None = None,
    mandatory_notices: Sequence[str] | None = None,
    max_numbers: int | None = None,
) -> OutputCheckResult:
    if not isinstance(text, str) or not text.strip():
        return OutputCheckResult(text=FALLBACK_EMPTY_MSG, modified=True, warnings=["empty_output"])

    original = text
    warnings: list[str] = []
    verified_sources: list[str] = []

    # 1. 내부 추론 태그(<think>) 및 제어문자 제거
    cleaned = THINK_BLOCK.sub("", text)
    if cleaned != text:
        warnings.append("stripped_think_block")
    cleaned = CONTROL_CHAR.sub("", cleaned)

    # 2. 시스템 프롬프트·예외 스택트레이스 유출 차단
    if INTERNAL_LEAK.search(cleaned):
        raise GuardrailError(FALLBACK_LEAK_MSG)

    # 3. 한자 혼입 차단
    if HAN_CHARACTER.search(cleaned):
        if raise_on_han:
            raise GuardrailError(FALLBACK_HAN_MSG)
        warnings.append("han_character_detected")

    # 4. 원칙 4: 의료 진단·장기요양 등급·대리 처리 완료 단정 차단 (v2.3: 재생성 허용 시 플래그 반환)
    if FORBIDDEN_DIAGNOSIS_OR_ACTION.search(cleaned):
        if raise_on_forbidden_claim:
            raise GuardrailError(FALLBACK_FORBIDDEN_CLAIM_MSG)
        return OutputCheckResult(
            text=FALLBACK_FORBIDDEN_CLAIM_MSG,
            modified=True,
            warnings=warnings + ["forbidden_diagnosis_or_action"],
            verified_source_ids=verified_sources,
            needs_regeneration=True,
            regeneration_reason="forbidden_claim",
        )

    # 4-1. 3.3E: 금지 슬롯 4종(민감번호·정확한 소득액·병명/복약·상세주소/성명) 요구 문장 제거·대체
    if FORBIDDEN_SLOT_REQUEST.search(cleaned):
        warnings.append("blocked_forbidden_slot_request")
        safe_sents = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", cleaned)
            if s.strip() and not FORBIDDEN_SLOT_REQUEST.search(s)
        ]
        cleaned = " ".join(safe_sents) if safe_sents else FALLBACK_FORBIDDEN_SLOT_MSG

    # 5. 개인정보(PII) 및 비밀키 재노출 마스킹 (공식 기관 유선번호 02/031 등은 안내용으로 보존)
    masked = mask_pii(cleaned, preserve_landline=True)
    if masked != cleaned:
        warnings.append("masked_pii_in_output")
        cleaned = masked

    # 6. 출처 ID 검증 훅 (검증된 ID는 메타에 보관하고 출력 본문에서는 근거 태그 제거)
    cited = SOURCE_TAG.findall(cleaned)
    if allowed_source_ids is not None:
        verified_sources = list(dict.fromkeys(cid for cid in cited if cid in allowed_source_ids))
        unverified = sorted(set(cited) - allowed_source_ids)
        if unverified:
            warnings.append(f"removed_unverified_sources:{unverified}")
    elif cited:
        verified_sources = list(dict.fromkeys(cited))

    # 7. 어색한 호칭 보정, 연도·단위 공백 정규화('2026 년'→'2026년'), 개인 자격 단정 완화
    cleaned = re.sub(r"(202[0-9])\s+년", r"\1년", cleaned)
    for pattern, repl in AWKWARD_HONORIFIC:
        replaced = pattern.sub(repl, cleaned)
        if replaced != cleaned:
            warnings.append("normalized_honorific")
            cleaned = replaced

    had_guarantee = bool(GUARANTEE_CLAIM.search(cleaned))
    if had_guarantee:
        for pattern, repl in DEFINITIVE_SOFTEN_RULES:
            replaced = pattern.sub(repl, cleaned)
            if replaced != cleaned:
                cleaned = replaced
        warnings.append("softened_definitive_claim")

    has_disclaimer = any(k in cleaned for k in ("최종 확인", "최종 결정", "변동될 수"))
    needs_disclaimer = (
        had_guarantee or (allowed_source_ids is None and bool(UNVERIFIED_FIGURE_CLAIM.search(cleaned)))
    ) and not has_disclaimer

    # 8. 원칙 6 단일 불변식(≤ 220자): 본문 + 필수 안내(면책·PII·공식 번호 2회 반복) + 선택 힌트 통합 예산 관리
    pref_list = [p.strip() for p in (preferred_phones or ()) if p and p.strip()]
    allowed_pool = [*pref_list, *(p.strip() for p in (allowed_phones or ()) if p and p.strip())]
    allowed_phone_digits = {re.sub(r"\D", "", p) for p in allowed_pool if re.sub(r"\D", "", p)}
    canonical_phone: str | None = None
    if pref_list:
        non_129_pref = [p for p in pref_list if re.sub(r"\D", "", p) != "129"]
        canonical_phone = non_129_pref[0] if non_129_pref else pref_list[0]

    # DB 공식 번호가 주어졌을 때 본문의 환각·임의 129 대체 번호를 검증된 공식 번호로 교정
    if ensure_phone_repeat and canonical_phone and allowed_phone_digits:
        corrected, phone_changed = _replace_ungrounded_phones(
            cleaned,
            allowed_digits=allowed_phone_digits,
            canonical_phone=canonical_phone,
        )
        if phone_changed:
            cleaned = corrected
            warnings.append("corrected_ungrounded_phone")

    body_phones = extract_official_phones(cleaned)
    target_phone: str | None = None
    if ensure_phone_repeat:
        # DB 공식 번호가 있으면 본문 내 검증된 번호를 우선 반복하고, 없으면 DB 공식 번호 -> 129 순으로 채택
        if body_phones:
            verified_body = (
                [p for p in body_phones if re.sub(r"\D", "", p) in allowed_phone_digits]
                if allowed_phone_digits
                else body_phones
            )
            pool = verified_body or body_phones
            non_129 = [p for p in pool if re.sub(r"\D", "", p) != "129"]
            target_phone = non_129[0] if non_129 else pool[0]
        elif canonical_phone:
            target_phone = canonical_phone
        else:
            target_phone = "129"

    mandatory_tail: list[str] = []
    if needs_disclaimer:
        if canonical_phone and re.sub(r"\D", "", canonical_phone) != "129" and "129" not in allowed_phone_digits:
            mandatory_tail.append(ELIGIBILITY_DISCLAIMER.replace("129 심사", "담당 기관 심사"))
        else:
            mandatory_tail.append(ELIGIBILITY_DISCLAIMER)
        warnings.append("appended_eligibility_disclaimer")
    for notice in (mandatory_notices or ()):
        n = (notice or "").strip()
        if n and n not in cleaned and n not in mandatory_tail:
            mandatory_tail.append(n)

    # 전화번호 2회 반복 필요 시 최대 예약 길이 산정 (본문 절단 후 1회도 안 남을 경우까지 고려)
    reserve_phone_chars = 0
    if ensure_phone_repeat and target_phone and not has_phone_repeat_2x(cleaned):
        reserve_phone_chars = len(f" 문의는 {target_phone}, {target_phone}번입니다.")

    mandatory_tail_text = " ".join(mandatory_tail)
    reserved = (len(mandatory_tail_text) + 1 if mandatory_tail_text else 0) + reserve_phone_chars
    body_budget = max(60, MAX_OUTPUT_CHARS - reserved)
    max_body_sents = max(1, MAX_OUTPUT_SENTENCES - len(mandatory_tail))
    spoken = _format_spoken_output(cleaned, max_chars=body_budget, max_sentences=max_body_sents)

    if spoken != cleaned:
        warnings.append("formatted_spoken_output")

    assembled = spoken
    if mandatory_tail_text:
        assembled = f"{assembled} {mandatory_tail_text}".strip() if assembled else mandatory_tail_text

    # 본문+필수안내 조립 후 실제 전화번호 2회 반복 여부 최종 확인 및 보정
    if ensure_phone_repeat and target_phone and not has_phone_repeat_2x(assembled):
        assembled_phones = extract_official_phones(assembled)
        if assembled_phones:
            non_129_a = [p for p in assembled_phones if p != "129"]
            rep_phone = non_129_a[0] if non_129_a else assembled_phones[0]
            phone_tail = f"번호는 {rep_phone}입니다."
        else:
            phone_tail = f"문의는 {target_phone}, {target_phone}번입니다."
        if len(assembled) + 1 + len(phone_tail) > MAX_OUTPUT_CHARS:
            trim_budget = max(40, MAX_OUTPUT_CHARS - len(phone_tail) - 1)
            assembled = _format_spoken_output(assembled, max_chars=trim_budget, max_sentences=MAX_OUTPUT_SENTENCES)
            if ensure_phone_repeat and not extract_official_phones(assembled) and phone_tail.startswith("번호는 "):
                phone_tail = f"문의는 {target_phone}, {target_phone}번입니다."
                trim_budget = max(40, MAX_OUTPUT_CHARS - len(phone_tail) - 1)
                assembled = _format_spoken_output(assembled, max_chars=trim_budget, max_sentences=MAX_OUTPUT_SENTENCES)
        assembled = f"{assembled} {phone_tail}".strip()
        warnings.append("appended_phone_repeat_2x")

    # 선택 힌트(coexisting_local_hint 등)는 220자 불변식 내에 들어갈 때만 부착
    for hint in (suffix_hints or ()):
        h = (hint or "").strip()
        if h and h not in assembled and len(assembled) + 1 + len(h) <= MAX_OUTPUT_CHARS:
            assembled = f"{assembled} {h}"

    cleaned = assembled

    if not cleaned:
        return OutputCheckResult(
            text=FALLBACK_EMPTY_MSG,
            modified=True,
            warnings=warnings + ["empty_after_clean"],
            verified_source_ids=verified_sources,
        )

    needs_regen = had_guarantee
    regen_reason: str | None = "forbidden_claim" if had_guarantee else None
    if max_numbers is not None:
        qcount = count_quant_numbers(cleaned)
        if qcount > max_numbers:
            warnings.append(f"quant_numbers_exceeded:{qcount}>{max_numbers}")
            if not needs_regen:
                needs_regen = True
                regen_reason = "too_many_numbers"

    return OutputCheckResult(
        text=cleaned,
        modified=(cleaned != original),
        warnings=warnings,
        verified_source_ids=verified_sources,
        needs_regeneration=needs_regen,
        regeneration_reason=regen_reason,
    )


# LangChain 에이전트 최종 응답 직전(1회) 출력 검사·정제 적용
@after_agent
def output_guardrail(state: AgentState, runtime: Runtime) -> dict | None:
    reply = state["messages"][-1]
    if not isinstance(reply, AIMessage):
        return None
    result = validate_and_sanitize_output(reply.text, raise_on_han=True)
    if result.modified:
        return {"messages": [reply.model_copy(update={"content": result.text})]}
    return None
