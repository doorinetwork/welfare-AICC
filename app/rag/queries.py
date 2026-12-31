import re
from collections.abc import Sequence

from app.guardrails import normalize_and_mask
from app.rag.keywords import BROAD, content_words
from app.schemas.intent import (
    MEDICAL_SEARCH_TERMS, PROGRAM_ALIASES, TOPIC_SWITCH_RE, IntentAnalysisResult, WelfareSlots,
    extract_all_services_rule, extract_search_topic_keywords,
)
from app.services.intent_service import build_standalone_query


CONTEXT_REFERENCE = re.compile(
    r"(?:그거|그것|그\s*(?:제도|지원|사업)|(?:아까|방금|앞서)\s*(?:말한|말씀|얘기|안내))"
)
ELLIPTICAL_FOLLOWUP = re.compile(
    r"(?:신청(?:\s*(?:방법|장소))?|접수처|신청처|자격|지원\s*금액|문의처)(?:은|는|이|가|을|를)?\s*"
    r"(?:어디(?:서|에)?|어떻게|얼마)?\s*"
    r"(?:해(?:요)?|하나요|하죠|예요|인가요|인지|알려\s*주(?:세요|실래요)|알려\s*줘)?[.!?]*"
)
APPLICATION_LOCATION = re.compile(r"(?:어디(?:서|에)?|신청처|접수처|신청\s*장소)")
MONTHLY_SUPPORT = re.compile(r"달마다|매달|매월|한\s*달에")
PAYMENT = re.compile(r"돈|받|지급|지원금|급여")
PUBLIC_PAYMENT = re.compile(r"(?:나라|정부|국가)에서.{0,18}(?:돈|지원금|급여)")
# 상위 제도명(예: 노인장기요양보험)만 남을 때 하위 급여·세부 단서를 P7 검색 질의에 보존
SUB_TOPIC_CLUES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"시설\s*급여|요양원"), "시설급여"),
    (re.compile(r"재가\s*급여|방문\s*요양|주야간\s*보호"), "재가급여"),
    (re.compile(r"복지\s*용구"), "복지용구"),
    (re.compile(r"본인\s*부담(?:금)?\s*(?:감경|경감|깎|줄|낮|면제)"), "본인부담금 감경"),
    (re.compile(r"진단\s*검사|감별\s*검사"), "치매검사비"),
    (re.compile(r"약값|약제비"), "치료관리비 약제비"),
)
EXPANSION_PURPOSES = {
    "ask.apply": ("접수처 구비서류", "온라인 신청"),
    "ask.contact": ("담당 기관 대표번호", "상담 문의처"),
    "ask.eligibility": ("선정기준 지원대상", "신청 자격"),
    "ask.amount": ("급여액 지원 한도", "지급액 본인부담"),
    "ask.explore": ("복지서비스 안내", "지원사업 개요"),
    "ctrl.correct": ("지원대상 선정기준", "제도 안내"),
}


def refers_to_context(text: str) -> bool:
    return bool(CONTEXT_REFERENCE.search(text) or ELLIPTICAL_FOLLOWUP.fullmatch(text.strip()))


def recent_programs(history: Sequence[tuple[str, str]]) -> list[str]:
    for role, message in reversed(history[-8:]):
        if role == "user" and (programs := extract_all_services_rule(normalize_and_mask(message))):
            return programs
    return []


def resolve_program(
    text: str, slots: WelfareSlots | None, history: Sequence[tuple[str, str]],
) -> tuple[str | None, str]:
    if TOPIC_SWITCH_RE.search(text):
        return None, "topic_switch"
    if "말고" in text or extract_all_services_rule(text) or extract_search_topic_keywords(text):
        return None, "current_topic"
    if not refers_to_context(text):
        return None, "not_required"
    if not history and not (slots and slots.service_name):
        m_ref = CONTEXT_REFERENCE.search(text)
        if m_ref and m_ref.start() > 0:
            prefix_words = content_words(text[:m_ref.start()])
            if len(prefix_words) >= 2 and any(w not in BROAD for w in prefix_words):
                return None, "current_topic"
    if slots and slots.service_name:
        return slots.service_name, "active_topic"
    programs = recent_programs(history)
    if len(programs) == 1:
        return programs[0], "history"
    return None, "ambiguous" if programs else "unresolved"


def rewrite(analysis: IntentAnalysisResult, *, context_text: str = "") -> str:
    purpose = None
    if analysis.intent == "ask.apply" and APPLICATION_LOCATION.search(analysis.cleaned_text):
        purpose = "신청처"
    elif (
        analysis.intent in ("ask.explore", "ask.amount")
        and not analysis.slots.service_name
        and not extract_search_topic_keywords(analysis.cleaned_text)
        and MONTHLY_SUPPORT.search(analysis.cleaned_text)
        and PAYMENT.search(analysis.cleaned_text)
        and not [
            w for w in content_words(analysis.cleaned_text)
            if w not in BROAD and w not in {"매달", "매월", "달마다", "사람", "매월", "수당", "지원금", "돈"}
        ]
    ):
        purpose = "매월 지급되는 현금성 복지 급여와 연금 지원 대상"
        slots = analysis.slots.model_copy(update={"query_keywords": []})
        return build_standalone_query(analysis.cleaned_text, analysis.intent, slots, purpose=purpose) or purpose
    base = (
        build_standalone_query(
            analysis.cleaned_text, analysis.intent, analysis.slots, purpose=purpose, context_text=context_text
        )
        or analysis.standalone_query
        or analysis.cleaned_text
    )
    if analysis.slots.service_name and analysis.cleaned_text:
        extras = [
            clue for pat, clue in SUB_TOPIC_CLUES
            if pat.search(analysis.cleaned_text) and clue not in base
        ]
        if extras:
            return f"{' '.join(extras)} {base}".strip()
    return base


def expand(analysis: IntentAnalysisResult, query: str) -> tuple[str, ...]:
    program = analysis.slots.service_name
    purposes = EXPANSION_PURPOSES.get(analysis.intent)
    if not purposes:
        return ()
    if not program:
        if set(MEDICAL_SEARCH_TERMS).intersection(extract_search_topic_keywords(analysis.cleaned_text)):
            purposes = ("수술비 본인부담 의료비 지원", "병원비 지원사업 신청 조건")
        elif MONTHLY_SUPPORT.search(analysis.cleaned_text) and PAYMENT.search(analysis.cleaned_text):
            purposes = ("공적연금 급여 정기 지급", "매월 현금 지급 복지수당 생활비 지원")
        elif PUBLIC_PAYMENT.search(analysis.cleaned_text):
            purposes = ("정부 지원금 복지 급여", "생활지원금 지급 대상")
        elif not analysis.slots.query_keywords and not analysis.slots.interest_theme:
            return ()

    aliases = [alias for alias, canonical in PROGRAM_ALIASES.items() if canonical == program and alias != program]
    alias = max(aliases, key=len, default=program)
    at_which_office = analysis.intent == "ask.apply" and APPLICATION_LOCATION.search(analysis.cleaned_text)
    first, second = ("접수처", "온라인 신청") if at_which_office else purposes
    proposals = (
        build_standalone_query(
            analysis.cleaned_text, analysis.intent, analysis.slots.model_copy(update={"service_name": alias}),
            purpose=first,
        ),
        build_standalone_query(analysis.cleaned_text, analysis.intent, analysis.slots, purpose=second),
    )
    seen = {"".join(query.casefold().split())}
    variants = []
    for proposal in proposals:
        if not proposal:
            continue
        variant = " ".join(proposal.split())
        key = "".join(variant.casefold().split())
        if key not in seen:
            seen.add(key)
            variants.append(variant)
    return tuple(variants)
