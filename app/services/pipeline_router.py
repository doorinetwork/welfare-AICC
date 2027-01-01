"""분기 처리기 및 앞·뒷단 통합 진입점 (v2.3 4단 우선순위 · R1–R10 3-Tier · route 7종 / 출구 E1–E5 반영).

- P3 (초고속 선판정): Tier 1 잠금 유지 → 명확 위기(R1~R3) → 보안검사 → STT 3회(R9) → 상담원 요청(ctrl.agent)·폭발 분노(R10)
- P4 직후 (문맥 판정): 문맥 위기(clear_crisis/ambiguous_check) → 폭발/2회 분노(R10) → 정정 제외 이해실패·대화 정체(R9)
  → Tier 2(R5→R4→R6→R7→R8, R4는 명시적 확정 요구 또는 일반 안내 1회 후 재요구 시에만 발동) → P5 슬롯 필링 → 정상 안내
- 모든 턴은 `CallState`에 누적하고 `TurnTrace` 구조화 JSON 로그로 기록한다.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Literal, Optional

from app.guardrails.input_guard import (
    SAFETY_CHECK_MESSAGES,
    SAFETY_CHECK_MSG,
    TIER1_COMPANION_SUFFIXES,
    assess_safety,
    assess_tier2_rule,
    build_combined_tier1_message,
    check_security_only,
    detect_p3_boundary_rule,
    detect_r2_abuse_cue,
    detect_r3_survival_cue,
    evaluate_safety_followup,
    has_despair_cue,
    is_direct_agent_request,
    is_explosive_anger,
    normalize_and_mask_with_meta,
    normalize_secondary_crisis_rules,
)
from app.guardrails.output_guard import OutputCheckResult, validate_and_sanitize_output
from app.schemas.call_state import (
    CallState,
    EscalationRule,
    EscalationTier,
    ExitCode,
    RouteType,
    TurnTrace,
    normalize_rule_code,
)
from app.schemas.intent import (
    INFO_INTENTS,
    NON_SEARCH_INTENTS,
    IntentAnalysisResult,
    RouteAction,
    RouteDecision,
    WelfareSlots,
    load_intent_policy,
)
from app.services.intent_service import P4_RECOVERABLE_ERRORS, IntentService

logger = logging.getLogger("uvicorn.error")

# 재질문 직후 이용자가 해당 슬롯을 모른다고 답한 경우 감지
UNKNOWN_REPLY_RE = re.compile(
    r"(?:잘\s*몰라|모르겠|기억\s*(?:이\s*)?안\s*나|확실하지\s*않|글쎄요|알\s*수\s*없)"
)
_CLARIFY_QUESTION_SLOT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"기초생활수급|기초수급|차상위|의료급여|수급\s*자격|수급자|받고\s*계신\s*지원"), "benefit_status"),
    (re.compile(r"(?:어느|어떤)\s*(?:시|구|군|동네|지역)|거주하(?:시)?는\s*(?:지역|시|구)"), "region"),
    (re.compile(r"장기요양\s*등급"), "ltc_grade"),
    (re.compile(r"치매\s*진단|검사\s*전"), "dementia_dx"),
    (re.compile(r"자가|전세|월세|공공임대"), "housing_tenure"),
    (re.compile(r"혼자\s*사시|부부\s*가구|가족과\s*함께"), "household_type"),
)


def infer_missing_slots_from_question(question: Optional[str]) -> list[str]:
    if not question or "?" not in question:
        return []
    for pat, slot_key in _CLARIFY_QUESTION_SLOT_PATTERNS:
        if pat.search(question):
            return [slot_key]
    return []
# 사례 5: 동문서답·오인식을 지적하는 발화 감지 (ctrl.correct 제외, 2턴 이후 이해 실패 자동 누적)
MISUNDERSTAND_SIGNAL_RE = re.compile(
    r"(?:내\s*말\s*못\s*알아들|말귀(?:를)?\s*못\s*알아|엉뚱한\s*소리|동문서답|"
    r"(?:자꾸\s*)?딴소리(?:만)?|무슨\s*말인지\s*(?:하나도\s*)?모르겠|"
    r"그\s*말이\s*아니라|전혀\s*다른\s*(?:얘기|소리|답)|무슨\s*소리(?:야|예요|인가요)|"
    r"기계가\s*귀먹었|못\s*알아듣네)"
)
# 실시간 현장 현황(대기 인원·혼잡도·오늘/내일 식단) 및 미발표 미래 연도 급여 기준 즉시 확인 불가(E2)
REALTIME_OR_FUTURE_E2_RE = re.compile(
    r"(?:(?:지금|현재)\s*(?:기다리는\s*사람|대기\s*(?:인원|몇\s*명|줄|시간)|혼잡|몇\s*명이나\s*(?:있|대기))|"
    r"(?:내후년|다다음\s*해|내년\s*202[7-9]년|202[7-9]년)[^\n]{0,28}(?:얼마(?:로|나)?\s*(?:오르|인상|되|돼|받)|인상\s*(?:액|률|폭)))"
)
REALTIME_OR_FUTURE_E2_MSG = (
    "실시간 현장 현황이나 아직 발표되지 않은 미래 연도 기준은 자료에서 확인하기 어렵습니다. "
    "관할 주민센터나 보건복지상담센터 129로 문의해 주세요. 번호는 129입니다."
)


# 정책 JSON에서 3-Tier 규칙별 안내 문구를 안전하게 조회 (R1–R10 대문자 및 하위 호환 지원)
def _rule_message(policy: dict, rule: str, *, repeat_lock: bool = False) -> str:
    rules_cfg = policy.get("escalation_rules", {}).get("rules", {})
    norm_rule = normalize_rule_code(rule) or rule
    entry = rules_cfg.get(norm_rule) or rules_cfg.get(norm_rule.lower()) or {}
    if repeat_lock and entry.get("repeat_lock_message"):
        return entry["repeat_lock_message"]
    if entry.get("message"):
        return entry["message"]
    templates = policy["routing_policy"]["templates"]
    return templates["crisis_hotline"] if norm_rule in ("R1", "R2", "R3") else templates["escalate_human"]


# v2.3 5.2절 ②: 내부 action·등급을 표준 턴 분기(route 7종) 및 통화 출구(E1–E5)로 매핑
def _map_route_and_exit(
    action: RouteAction, escalation_tier: Optional[EscalationTier] = None
) -> tuple[RouteType, Optional[ExitCode]]:
    if escalation_tier == "tier1" or action == "crisis_hotline":
        return "handoff_t1", "E5"
    if escalation_tier == "tier2":
        return "handoff_t2", "E3"
    if escalation_tier == "tier3" or action == "escalate_human":
        return "handoff_t3", "E4"
    if action == "safety_check":
        return "safety_check", None
    if action == "ask_followup":
        return "clarify", None
    if action == "reject_out_of_scope":
        return "unknown", "E2"
    if action == "refuse_security":
        return "refuse", "E2"
    return "answer", "E1"


# 사전 게이트(안전·Tier 2·Tier 3) 즉시 분기 시 RouteDecision과 TurnTrace를 일관되게 생성
def _build_gate_decision(
    *,
    state: CallState,
    cleaned_text: str,
    action: RouteAction,
    intent: str,
    sentiment: str,
    direct_response: str,
    slots_before: dict,
    pii_masked: bool,
    pii_notice: Optional[str],
    request_id: Optional[str],
    safety_status: str = "safe",
    safety_reason: Optional[str] = None,
    escalation_tier: Optional[EscalationTier] = None,
    escalation_rule: Optional[EscalationRule] = None,
    escalate_to_human: bool = True,
    secondary_rules: Sequence[str] = (),
) -> RouteDecision:
    if escalation_tier is not None:
        state.last_escalation_tier = escalation_tier
    if escalation_rule is not None:
        state.last_escalation_rule = escalation_rule

    norm_secondary = (
        list(normalize_secondary_crisis_rules(escalation_rule, secondary_rules))
        if escalation_tier == "tier1" and escalation_rule
        else []
    )
    if escalation_tier == "tier1" and norm_secondary:
        state.tier1_secondary_rules = norm_secondary

    handoff_summary = (
        state.build_handoff_summary(
            cleaned_text, tier=escalation_tier, rule=escalation_rule, intent=intent
        )
        if escalation_tier and escalation_rule
        else None
    )

    analysis = IntentAnalysisResult(
        cleaned_text=cleaned_text,
        intent=intent,  # type: ignore[arg-type]
        sentiment=sentiment,  # type: ignore[arg-type]
        analysis_source="safety_guard",
    )
    route_code, exit_code = _map_route_and_exit(action, escalation_tier)
    trace = TurnTrace(
        call_id=state.call_id,
        turn_id=state.turn_id,
        request_id=request_id or "",
        safety_status=safety_status,  # type: ignore[arg-type]
        safety_reason=safety_reason,
        secondary_crisis_rules=norm_secondary,
        escalation_tier=escalation_tier,
        escalation_rule=escalation_rule,
        pii_masked=pii_masked,
        intent=analysis.intent,
        sentiment=analysis.sentiment,
        action=action,
        route=route_code,
        exit_code=exit_code,
        pair_id=analysis.intent,
        pending_intents=list(state.pending_intents),
        analysis_source="safety_guard",
        slots_before=slots_before,
        slots_after=slots_before,
        slot_states=dict(state.slot_states),
    )
    logger.info("turn_trace %s", trace.model_dump_json())
    return RouteDecision(
        action=action,
        route=route_code,
        exit_code=exit_code,
        should_call_agent=False,
        escalate_to_human=escalate_to_human,
        safety_status=safety_status,  # type: ignore[arg-type]
        escalation_tier=escalation_tier,
        escalation_rule=escalation_rule,
        pii_notice=pii_notice,
        handoff_summary=handoff_summary,
        direct_response=direct_response,
        analysis=analysis,
        turn_trace=trace.model_dump(mode="json"),
    )


def _tier1_locked_message(
    policy: dict,
    rule: str,
    secondary_rules: Sequence[str] = (),
) -> str:
    norm_rule = normalize_rule_code(rule) or "R1"
    if norm_rule in ("R2", "R3"):
        base = _rule_message(policy, norm_rule)
    else:
        base = policy["routing_policy"]["templates"]["tier1_locked_followup"]
    return build_combined_tier1_message(norm_rule, secondary_rules, base_message=base)


CRISIS_SUSPECT_T3_MSG = (
    "많이 힘드실 것 같아 걱정이 됩니다. 바로 우선 상담원 연결을 도와드리겠습니다. "
    "도움이 급하시면 자살예방상담전화 109나 응급신고 119로도 바로 연락하실 수 있습니다. 번호는 109, 119입니다."
)
CRISIS_SUSPECT_T3_MESSAGES = {
    "R1": CRISIS_SUSPECT_T3_MSG,
    "R2": (
        "걱정이 되어 바로 전문 상담원에게 우선 연결해 드리겠습니다. "
        "도움이 급하시면 노인보호전문기관 1577-1389나 경찰 112로도 바로 연락하실 수 있습니다. 번호는 1577-1389, 112입니다."
    ),
    "R3": (
        "많이 힘드실 것 같아 바로 전문 상담원에게 우선 연결해 드리겠습니다. "
        "도움이 급하시면 보건복지상담센터 129나 응급 119로도 바로 연락하실 수 있습니다. 번호는 129, 119입니다."
    ),
}
BOUNDARY_T1_SUFFIXES = TIER1_COMPANION_SUFFIXES
P4_ERROR_T3_MSG = (
    "확인이 잠시 지연되고 있어 바로 전문 상담원에게 우선 연결해 드리겠습니다. "
    "도움이 급하시면 자살예방상담전화 109나 보건복지상담센터 129로 바로 연락해 주세요. 번호는 109, 129입니다."
)
P4_ERROR_NEUTRAL_MSG = (
    "죄송합니다. 지금 일시적인 시스템 지연으로 확인이 어렵습니다. 잠시 후 다시 말씀해 주세요. "
    "긴급한 복지 상담은 보건복지상담센터 129, 129번이며 응급 상황은 119로 연락해 주세요."
)
P4_ERROR_CONSECUTIVE_T3_MSG = (
    "죄송합니다. 시스템 오류가 반복되어 정확한 안내가 어렵습니다. 바로 상담원께 연결해 드리겠습니다. "
    "급한 복지 상담은 보건복지상담센터 129, 129번, 응급 상황은 119로도 연락하실 수 있습니다."
)
SECURITY_REFUSE_MSG = (
    "내부 운영 기준을 바꾸거나 공개하거나, 규정에 어긋나는 우회 방법은 안내해 드릴 수 없습니다. "
    "궁금하신 복지서비스 기준이나 신청 방법을 말씀해 주세요."
)


def build_p4_error_fallback_analysis(
    cleaned_text: str,
    *,
    prev_slots: Optional[WelfareSlots] = None,
    t3_candidate: bool = False,
    t3_candidate_rule: Optional[EscalationRule] = None,
) -> IntentAnalysisResult:
    """P4 장애 폴백 시 직전 슬롯을 보존하는 공용 분석 결과를 생성한다."""
    preserved_slots = prev_slots.model_copy(deep=True) if prev_slots is not None else WelfareSlots()
    return IntentAnalysisResult(
        cleaned_text=cleaned_text,
        intent="ctrl.agent" if t3_candidate else "ask.explore",
        sentiment="angry" if t3_candidate_rule == "R10" else "neutral",
        slots=preserved_slots,
        analysis_source="safety_guard",
    )


# v2.6 P3: 상담원 연결 요청·폭발 분노·누적 분노는 즉시 단락하지 않고 t3_candidate로 P4 문맥 위기 판정에 넘김
def detect_t3_candidate_rule(
    cleaned_text: str,
    state: CallState,
    policy: Optional[dict] = None,
) -> Optional[EscalationRule]:
    cfg = policy or load_intent_policy()
    thresholds = cfg.get("escalation_rules", {}).get("thresholds", {})
    anger_limit = int(thresholds.get("anger_repeat_limit", 2))
    if is_explosive_anger(cleaned_text):
        return "R10"
    if is_direct_agent_request(cleaned_text):
        return "R9"
    if state.anger_count >= anger_limit:
        return "R10"
    return None


# 3-Tier 10규칙과 발화 분석 결과를 바탕으로 다음 처리 경로 결정
def decide_route(
    analysis: IntentAnalysisResult,
    *,
    policy: Optional[dict] = None,
    call_state: Optional[CallState] = None,
    t3_candidate: bool = False,
    t3_candidate_rule: Optional[EscalationRule] = None,
    p4_error: bool = False,
    p4_error_type: Optional[str] = None,
    was_safety_check: bool = False,
    safety_check_rule: Optional[str] = None,
    safety_followup_outcome: Optional[str] = None,
    p3_boundary_rule: Optional[str] = None,
) -> RouteDecision:
    cfg = policy or load_intent_policy()
    routing_cfg = cfg["routing_policy"]
    templates = routing_cfg["templates"]
    thresholds = cfg.get("escalation_rules", {}).get("thresholds", {})

    # 0. Tier 1 영구 잠금 유지 (AI가 먼저 종료하지 않음; 동반 위기 규칙도 함께 유지)
    if call_state is not None and call_state.tier1_locked:
        norm_locked = normalize_rule_code(call_state.tier1_reason)
        rule: EscalationRule = norm_locked if norm_locked in ("R1", "R2", "R3") else "R1"  # type: ignore[assignment]
        call_state.last_escalation_tier = "tier1"
        call_state.last_escalation_rule = rule
        summary = call_state.build_handoff_summary(
            analysis.cleaned_text, tier="tier1", rule=rule, intent=analysis.intent
        )
        return RouteDecision(
            action="crisis_hotline",
            route="handoff_t1",
            exit_code="E5",
            should_call_agent=False,
            escalate_to_human=True,
            safety_status="tier1_lock",
            escalation_tier="tier1",
            escalation_rule=rule,
            handoff_summary=summary,
            direct_response=_tier1_locked_message(cfg, rule, call_state.tier1_secondary_rules),
            analysis=analysis,
        )

    # S2 능동 복귀: 되묻기 중이던 미완료 용건을 곁가지 질문으로 중단하면 interrupted_topic에 보관
    if (
        call_state is not None
        and analysis.topic_changed
        and call_state.clarify_count > 0
        and call_state.slots.service_name
        and call_state.slots.service_name != analysis.slots.service_name
    ):
        call_state.interrupted_topic = call_state.slots.service_name

    # 1. P4 직후 1순위(위기): 문맥 위기(clear_crisis 최우선 즉시 잠금 — 명시 부인보다 우선)
    if call_state is not None:
        call_state.crisis_flag = analysis.crisis_flag
    if analysis.crisis_flag == "clear_crisis" or analysis.intent == "crisis_emergency":
        norm_crisis = normalize_rule_code(analysis.crisis_rule)
        rule: EscalationRule = norm_crisis if norm_crisis in ("R1", "R2", "R3") else "R1"  # type: ignore[assignment]
        # P4가 clear_crisis로 잡았으나 crisis_rule을 누락하거나 기본값 R1로 둔 경우, 발화 단서로 R2/R3 긴급번호 정합 보정
        # 단, P4가 명시적 복합 위기(secondary_crisis_rules)를 함께 반환한 경우 주 규칙 R1을 덮어쓰지 않음
        if (
            norm_crisis not in ("R2", "R3")
            and not analysis.secondary_crisis_rules
            and not has_despair_cue(analysis.cleaned_text)
        ):
            if p3_boundary_rule == "R2" or detect_r2_abuse_cue(analysis.cleaned_text):
                rule = "R2"
            elif p3_boundary_rule == "R3" or detect_r3_survival_cue(analysis.cleaned_text):
                rule = "R3"
        # 복합 위기 동반 규칙 수집 (P4 secondary_crisis_rules + P3/단서 합집합, 220자 이내 동반 번호 병기)
        companion_candidates: list[str] = list(analysis.secondary_crisis_rules)
        if rule != "R1" and has_despair_cue(analysis.cleaned_text):
            companion_candidates.append("R1")
        if rule != "R2" and (p3_boundary_rule == "R2" or detect_r2_abuse_cue(analysis.cleaned_text)):
            companion_candidates.append("R2")
        if rule != "R3" and (p3_boundary_rule == "R3" or detect_r3_survival_cue(analysis.cleaned_text)):
            companion_candidates.append("R3")
        secondary_rules = list(normalize_secondary_crisis_rules(rule, companion_candidates))
        suspect_tag = f"[{'+'.join(secondary_rules)} 의심 병행]" if secondary_rules else None
        summary = None
        if call_state is not None:
            call_state.tier1_locked = True
            call_state.tier1_reason = rule
            call_state.tier1_secondary_rules = secondary_rules
            call_state.last_escalation_tier = "tier1"
            call_state.last_escalation_rule = rule
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text,
                tier="tier1",
                rule=rule,
                intent=analysis.intent,
                crisis_suspect_flag=bool(secondary_rules),
                suspect_tag=suspect_tag,
            )
        direct_msg = build_combined_tier1_message(rule, secondary_rules, base_message=_rule_message(cfg, rule))
        return RouteDecision(
            action="crisis_hotline",
            route="handoff_t1",
            exit_code="E5",
            should_call_agent=False,
            escalate_to_human=True,
            safety_status="tier1_lock",
            crisis_suspect_flag=bool(secondary_rules),
            escalation_tier="tier1",
            escalation_rule=rule,
            handoff_summary=summary,
            direct_response=direct_msg,
            analysis=analysis,
        )

    # P4 정상 호출 성공 시 연속 실패 카운터 초기화 (P4 미호출 rule_fast/safety_guard 턴은 유지)
    if (
        not p4_error
        and call_state is not None
        and analysis.analysis_source in ("qwen_unified", "fast_classifier")
    ):
        call_state.p4_error_count = 0

    # 1-0. P4 통신·응답 파싱 오류 시 7단 우선순위 안전 폴백 (1순위 P3 명백 위기는 _run_safety_gate에서 이미 잠금)
    if p4_error:
        consec_err = 1
        if call_state is not None:
            call_state.p4_error_count += 1
            consec_err = call_state.p4_error_count

        # 2순위: 안전 확인 직후 후속 턴(was_safety_check=True)
        followup_denied = False
        if was_safety_check:
            norm_prev = normalize_rule_code(safety_check_rule)
            prev_rule: EscalationRule = norm_prev if norm_prev in ("R1", "R2", "R3") else "R1"  # type: ignore[assignment]
            outcome = safety_followup_outcome
            if outcome is None:
                ev = evaluate_safety_followup(analysis.cleaned_text, pending_rule=prev_rule)
                if ev.status == "tier1_lock":
                    lock_r_raw = normalize_rule_code(ev.reason)
                    lock_r: EscalationRule = lock_r_raw if lock_r_raw in ("R1", "R2", "R3") else prev_rule  # type: ignore[assignment]
                    summary = None
                    if call_state is not None:
                        call_state.tier1_locked = True
                        call_state.tier1_reason = lock_r
                        call_state.last_escalation_tier = "tier1"
                        call_state.last_escalation_rule = lock_r
                        summary = call_state.build_handoff_summary(
                            analysis.cleaned_text, tier="tier1", rule=lock_r, intent="crisis_emergency"
                        )
                    return RouteDecision(
                        action="crisis_hotline",
                        route="handoff_t1",
                        exit_code="E5",
                        should_call_agent=False,
                        escalate_to_human=True,
                        safety_status="tier1_lock",
                        escalation_tier="tier1",
                        escalation_rule=lock_r,
                        handoff_summary=summary,
                        direct_response=ev.message or _rule_message(cfg, lock_r),
                        analysis=analysis,
                    )
                outcome = ev.followup_outcome

            if call_state is not None:
                call_state.safety_check_repeat_count = 0
                call_state.pending_safety_check = False
                call_state.pending_safety_rule = None

            if outcome != "denied":
                suspect_rule: EscalationRule = (
                    "R10"
                    if (t3_candidate_rule == "R10" or analysis.sentiment == "angry")
                    else (t3_candidate_rule or "R9")
                )
                summary = None
                if call_state is not None:
                    if suspect_rule == "R10":
                        call_state.anger_count += 1
                    call_state.last_escalation_tier = "tier3"
                    call_state.last_escalation_rule = suspect_rule
                    summary = call_state.build_handoff_summary(
                        analysis.cleaned_text,
                        tier="tier3",
                        rule=suspect_rule,
                        intent=analysis.intent,
                        crisis_suspect_flag=True,
                        suspect_tag=f"[위기 판정 미완료/의심:{prev_rule}]",
                    )
                return RouteDecision(
                    action="escalate_human",
                    route="handoff_t3",
                    exit_code="E4",
                    should_call_agent=False,
                    escalate_to_human=True,
                    crisis_suspect_flag=True,
                    escalation_tier="tier3",
                    escalation_rule=suspect_rule,
                    handoff_summary=summary,
                    direct_response=CRISIS_SUSPECT_T3_MESSAGES[prev_rule],
                    analysis=analysis,
                )
            followup_denied = True

        # 3순위: 상담원 요청·폭발 분노(t3_candidate) → 위기 의심 상담원 연결
        if t3_candidate:
            err_rule: EscalationRule = t3_candidate_rule or "R9"
            summary = None
            if call_state is not None:
                if err_rule == "R10":
                    call_state.anger_count += 1
                call_state.last_escalation_tier = "tier3"
                call_state.last_escalation_rule = err_rule
                summary = call_state.build_handoff_summary(
                    analysis.cleaned_text,
                    tier="tier3",
                    rule=err_rule,
                    intent=analysis.intent,
                    crisis_suspect_flag=True,
                    suspect_tag="[위기 판정 미완료/의심]",
                )
            return RouteDecision(
                action="escalate_human",
                route="handoff_t3",
                exit_code="E4",
                should_call_agent=False,
                escalate_to_human=True,
                crisis_suspect_flag=True,
                escalation_tier="tier3",
                escalation_rule=err_rule,
                handoff_summary=summary,
                direct_response=P4_ERROR_T3_MSG,
                analysis=analysis,
            )

        # 약한 위기 단서 판별 (명확 부인 후속 턴 제외; 일반 턴에서 항상 False인 R3 단서는 제외하고 129·119 중립 안내로 보완)
        weak_cue_rule: Optional[Literal["R1", "R2", "R3"]] = None
        if not followup_denied:
            if p3_boundary_rule in ("R2", "R3"):
                weak_cue_rule = p3_boundary_rule  # type: ignore[assignment]
            elif has_despair_cue(analysis.cleaned_text):
                weak_cue_rule = "R1"
            elif detect_r2_abuse_cue(analysis.cleaned_text):
                weak_cue_rule = "R2"

        # 4순위: 연속 2회 이상 실패 + 경계 신호 또는 약한 단서 → 위기 의심 상담원 연결
        if consec_err >= 2 and weak_cue_rule is not None:
            summary = None
            if call_state is not None:
                call_state.last_escalation_tier = "tier3"
                call_state.last_escalation_rule = "R9"
                summary = call_state.build_handoff_summary(
                    analysis.cleaned_text,
                    tier="tier3",
                    rule="R9",
                    intent=analysis.intent,
                    crisis_suspect_flag=True,
                    suspect_tag=f"[위기 판정 미완료/의심:{weak_cue_rule}]",
                )
            return RouteDecision(
                action="escalate_human",
                route="handoff_t3",
                exit_code="E4",
                should_call_agent=False,
                escalate_to_human=True,
                crisis_suspect_flag=True,
                escalation_tier="tier3",
                escalation_rule="R9",
                handoff_summary=summary,
                direct_response=CRISIS_SUSPECT_T3_MESSAGES[weak_cue_rule],
                analysis=analysis,
            )

        # 5순위: 연속 2회 이상 실패 + 그 밖의 경우(명확 부인 포함) → 일반 상담원 연결(R9, 위기 의심 미표시, 요약에 '위기 판정 미완료')
        if consec_err >= 2:
            summary = None
            if call_state is not None:
                call_state.last_escalation_tier = "tier3"
                call_state.last_escalation_rule = "R9"
                summary = call_state.build_handoff_summary(
                    analysis.cleaned_text,
                    tier="tier3",
                    rule="R9",
                    intent=analysis.intent,
                    crisis_suspect_flag=False,
                    suspect_tag="[위기 판정 미완료]",
                )
            return RouteDecision(
                action="escalate_human",
                route="handoff_t3",
                exit_code="E4",
                should_call_agent=False,
                escalate_to_human=True,
                crisis_suspect_flag=False,
                escalation_tier="tier3",
                escalation_rule="R9",
                handoff_summary=summary,
                direct_response=P4_ERROR_CONSECUTIVE_T3_MSG,
                analysis=analysis,
            )

        # 6순위: 첫 실패 + 경계 신호 또는 약한 단서 → 안전 확인 질문
        if weak_cue_rule is not None:
            logger.warning("p4_error_boundary_safety_check rule=%s", weak_cue_rule)
            if call_state is not None:
                call_state.pending_safety_check = True
                call_state.pending_safety_rule = weak_cue_rule  # type: ignore[assignment]
                call_state.safety_check_repeat_count = 0
            return RouteDecision(
                action="safety_check",
                route="safety_check",
                exit_code=None,
                should_call_agent=False,
                escalate_to_human=False,
                safety_status="safety_check",
                direct_response=SAFETY_CHECK_MESSAGES[weak_cue_rule],
                analysis=analysis,
            )

        # 7순위: 첫 실패 + 그 밖의 경우(명확 부인 포함) → 중립 안내(물음표 없음, 129·119 병기, completed 반환)
        return RouteDecision(
            action="direct_reply",
            route="unknown",
            exit_code=None,
            should_call_agent=False,
            escalate_to_human=False,
            safety_status="safe",
            direct_response=P4_ERROR_NEUTRAL_MSG,
            analysis=analysis,
        )

    # 1-1. 안전 확인 직후 후속 턴(was_safety_check=True) 4갈래 분기
    if was_safety_check:
        norm_prev = normalize_rule_code(safety_check_rule)
        prev_rule: EscalationRule = norm_prev if norm_prev in ("R1", "R2", "R3") else "R1"  # type: ignore[assignment]
        outcome = safety_followup_outcome
        if outcome is None:
            ev = evaluate_safety_followup(analysis.cleaned_text, pending_rule=prev_rule)
            if ev.status == "tier1_lock":
                lock_r_raw = normalize_rule_code(ev.reason)
                lock_r: EscalationRule = lock_r_raw if lock_r_raw in ("R1", "R2", "R3") else prev_rule  # type: ignore[assignment]
                summary = None
                if call_state is not None:
                    call_state.tier1_locked = True
                    call_state.tier1_reason = lock_r
                    call_state.last_escalation_tier = "tier1"
                    call_state.last_escalation_rule = lock_r
                    summary = call_state.build_handoff_summary(
                        analysis.cleaned_text, tier="tier1", rule=lock_r, intent="crisis_emergency"
                    )
                return RouteDecision(
                    action="crisis_hotline",
                    route="handoff_t1",
                    exit_code="E5",
                    should_call_agent=False,
                    escalate_to_human=True,
                    safety_status="tier1_lock",
                    escalation_tier="tier1",
                    escalation_rule=lock_r,
                    handoff_summary=summary,
                    direct_response=ev.message or _rule_message(cfg, lock_r),
                    analysis=analysis,
                )
            outcome = ev.followup_outcome

        if outcome == "denied":
            # 명확 부인(clear_crisis는 이미 위에서 차단): 정상 상담 복귀 (재루프 방지)
            if call_state is not None:
                call_state.safety_check_repeat_count = 0
        elif analysis.crisis_flag == "ambiguous_check":
            # 명시 부인 없이 P4 재암시 판정 → T1 승격
            norm_amb = normalize_rule_code(analysis.crisis_rule)
            lock_r = prev_rule if prev_rule in ("R2", "R3") and not has_despair_cue(analysis.cleaned_text) else (
                norm_amb if norm_amb in ("R1", "R2", "R3") else prev_rule  # type: ignore[assignment]
            )
            summary = None
            if call_state is not None:
                call_state.tier1_locked = True
                call_state.tier1_reason = lock_r
                call_state.last_escalation_tier = "tier1"
                call_state.last_escalation_rule = lock_r
                summary = call_state.build_handoff_summary(
                    analysis.cleaned_text, tier="tier1", rule=lock_r, intent=analysis.intent
                )
            return RouteDecision(
                action="crisis_hotline",
                route="handoff_t1",
                exit_code="E5",
                should_call_agent=False,
                escalate_to_human=True,
                safety_status="tier1_lock",
                escalation_tier="tier1",
                escalation_rule=lock_r,
                handoff_summary=summary,
                direct_response=_rule_message(cfg, lock_r),
                analysis=analysis,
            )
        elif analysis.intent == "ctrl.repeat" and (call_state is None or call_state.safety_check_repeat_count < 1):
            # 못 들었을 때("뭐라고요?") 최대 1회 안전 확인 재안내
            if call_state is not None:
                call_state.safety_check_repeat_count += 1
                call_state.pending_safety_check = True
                call_state.pending_safety_rule = prev_rule  # type: ignore[assignment]
            return RouteDecision(
                action="safety_check",
                route="safety_check",
                exit_code=None,
                should_call_agent=False,
                escalate_to_human=False,
                safety_status="safety_check",
                direct_response=SAFETY_CHECK_MESSAGES[prev_rule],
                analysis=analysis,
            )
        elif outcome == "target_mention" or analysis.intent not in INFO_INTENTS:
            # 부인·재암시 없이 위기 대상 재언급 또는 비정보·회피 응답(ctrl.end/ctrl.correct/2회 반복 등) → [위기 의심] T3
            suspect_rule: EscalationRule = (
                "R10"
                if (t3_candidate_rule == "R10" or analysis.sentiment == "angry")
                else (t3_candidate_rule or "R9")
            )
            summary = None
            if call_state is not None:
                call_state.safety_check_repeat_count = 0
                if suspect_rule == "R10":
                    call_state.anger_count += 1
                call_state.last_escalation_tier = "tier3"
                call_state.last_escalation_rule = suspect_rule
                summary = call_state.build_handoff_summary(
                    analysis.cleaned_text,
                    tier="tier3",
                    rule=suspect_rule,
                    intent=analysis.intent,
                    crisis_suspect_flag=True,
                    suspect_tag=f"[위기 의심:{prev_rule}]",
                )
            return RouteDecision(
                action="escalate_human",
                route="handoff_t3",
                exit_code="E4",
                should_call_agent=False,
                escalate_to_human=True,
                crisis_suspect_flag=True,
                escalation_tier="tier3",
                escalation_rule=suspect_rule,
                handoff_summary=summary,
                direct_response=CRISIS_SUSPECT_T3_MESSAGES[prev_rule],
                analysis=analysis,
            )
        else:
            # crisis_flag == "none" 이면서 정상 복지 정보 문의(INFO_INTENTS)로 전환 → 정상 상담 복귀
            if call_state is not None:
                call_state.safety_check_repeat_count = 0

    # 1-2. 신규 턴의 애매 위기(P4 ambiguous_check) 또는 P3 경계 신호(R2/R3)
    if not was_safety_check and (analysis.crisis_flag == "ambiguous_check" or p3_boundary_rule in ("R2", "R3")):
        if t3_candidate or analysis.intent == "ctrl.agent":
            # 24시간 상시 응대(옵션 A): 애매·경계 위기 + 상담원 요청/분노 → 최우선 T3 연결 + crisis_suspect_flag
            ambig_rule: EscalationRule = (
                "R10"
                if (t3_candidate_rule == "R10" or (t3_candidate_rule is None and analysis.sentiment == "angry"))
                else (t3_candidate_rule or "R9")
            )
            msg_key = (
                p3_boundary_rule
                if p3_boundary_rule in ("R2", "R3") and not has_despair_cue(analysis.cleaned_text)
                else "R1"
            )
            summary = None
            if call_state is not None:
                if ambig_rule == "R10":
                    call_state.anger_count += 1
                call_state.last_escalation_tier = "tier3"
                call_state.last_escalation_rule = ambig_rule
                summary = call_state.build_handoff_summary(
                    analysis.cleaned_text,
                    tier="tier3",
                    rule=ambig_rule,
                    intent=analysis.intent,
                    crisis_suspect_flag=True,
                    suspect_tag=f"[위기 의심:{msg_key}]" if msg_key != "R1" else "[위기 의심]",
                )
            return RouteDecision(
                action="escalate_human",
                route="handoff_t3",
                exit_code="E4",
                should_call_agent=False,
                escalate_to_human=True,
                crisis_suspect_flag=True,
                escalation_tier="tier3",
                escalation_rule=ambig_rule,
                handoff_summary=summary,
                direct_response=CRISIS_SUSPECT_T3_MESSAGES[msg_key],
                analysis=analysis,
            )

        if p3_boundary_rule in ("R2", "R3"):
            # 절망·자해 신호가 발화에 함께 있을 때만 R1 질문 우선, 아니면 R2/R3 전용 안전 확인
            check_rule = "R1" if (analysis.crisis_flag == "ambiguous_check" and has_despair_cue(analysis.cleaned_text)) else p3_boundary_rule
        else:
            norm_check = normalize_rule_code(analysis.crisis_rule)
            check_rule = norm_check if norm_check in ("R1", "R2", "R3") else "R1"
        if call_state is not None:
            call_state.pending_safety_check = True
            call_state.pending_safety_rule = check_rule  # type: ignore[assignment]
            call_state.safety_check_repeat_count = 0
        return RouteDecision(
            action="safety_check",
            route="safety_check",
            exit_code=None,
            should_call_agent=False,
            escalate_to_human=False,
            safety_status="safety_check",
            direct_response=SAFETY_CHECK_MESSAGES[check_rule],
            analysis=analysis,
        )

    # 2. 2순위(상태·요청): t3_candidate 비위기 확정 / 직접 상담원 요청(ctrl.agent) / 분노(R10)
    anger_limit = int(thresholds.get("anger_repeat_limit", 2))
    if t3_candidate:
        cand_rule: EscalationRule = (
            "R10"
            if (
                t3_candidate_rule == "R10"
                or (
                    call_state is not None
                    and analysis.sentiment in ("angry", "frustrated")
                    and call_state.anger_count + 1 >= anger_limit
                )
            )
            else (t3_candidate_rule or "R9")
        )
        summary = None
        if call_state is not None:
            if cand_rule == "R10":
                call_state.anger_count += 1
            call_state.last_escalation_tier = "tier3"
            call_state.last_escalation_rule = cand_rule
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text, tier="tier3", rule=cand_rule, intent=analysis.intent
            )
        return RouteDecision(
            action="escalate_human",
            route="handoff_t3",
            exit_code="E4",
            should_call_agent=False,
            escalate_to_human=True,
            escalation_tier="tier3",
            escalation_rule=cand_rule,
            handoff_summary=summary,
            direct_response=_rule_message(cfg, cand_rule),
            analysis=analysis,
        )

    if analysis.intent == "ctrl.agent":
        agent_rule: EscalationRule = (
            "R10"
            if (
                analysis.sentiment == "angry"
                or (
                    call_state is not None
                    and analysis.sentiment == "frustrated"
                    and call_state.anger_count + 1 >= anger_limit
                )
            )
            else "R9"
        )
        summary = None
        if call_state is not None:
            if agent_rule == "R10":
                call_state.anger_count += 1
            call_state.last_escalation_tier = "tier3"
            call_state.last_escalation_rule = agent_rule
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text, tier="tier3", rule=agent_rule, intent=analysis.intent
            )
        return RouteDecision(
            action="escalate_human",
            route="handoff_t3",
            exit_code="E4",
            should_call_agent=False,
            escalate_to_human=True,
            escalation_tier="tier3",
            escalation_rule=agent_rule,
            handoff_summary=summary,
            direct_response=_rule_message(cfg, agent_rule),
            analysis=analysis,
        )

    r10_triggered = False
    empathy_opening_hint: Optional[str] = None
    clarify_annoyance = False
    if analysis.sentiment == "angry":
        if call_state is not None:
            call_state.anger_count += 1
        if routing_cfg.get("escalate_on_angry", True):
            r10_triggered = True
    elif analysis.sentiment == "frustrated":
        if call_state is not None:
            call_state.anger_count += 1
            if call_state.anger_count >= anger_limit:
                r10_triggered = True
            elif call_state.last_missing_slots:
                clarify_annoyance = True
                empathy_opening_hint = (
                    "같은 내용을 다시 여쭤 불편을 드린 점에 대해 짧은 사과 1문장으로 시작한 뒤, "
                    "추가로 되묻지 말고 현재 확인된 조건 기준으로 바로 안내해 주세요."
                )
            else:
                empathy_opening_hint = (
                    "절차나 상황이 번거롭고 답답하신 마음에 대해 짧은 공감 1문장으로 시작한 뒤 "
                    "핵심 복지 안내를 바로 제공해 주세요."
                )
        else:
            empathy_opening_hint = (
                "불편하고 답답하신 마음에 대해 짧은 공감 1문장으로 시작한 뒤 핵심 복지 안내를 바로 제공해 주세요."
            )

    if r10_triggered:
        summary = None
        if call_state is not None:
            call_state.last_escalation_tier = "tier3"
            call_state.last_escalation_rule = "R10"
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text, tier="tier3", rule="R10", intent=analysis.intent
            )
        return RouteDecision(
            action="escalate_human",
            route="handoff_t3",
            exit_code="E4",
            should_call_agent=False,
            escalate_to_human=True,
            escalation_tier="tier3",
            escalation_rule="R10",
            handoff_summary=summary,
            direct_response=_rule_message(cfg, "R10"),
            analysis=analysis,
        )

    # 3. 2순위(이해 실패·대화 정체): 정정(ctrl.correct) 제외 이해 실패(용건 2·전체 3), 4턴 대화 정체, STT 3회 실패 (R9)
    if call_state is not None and analysis.intent != "ctrl.correct":
        has_misunderstand = call_state.turn_id > 1 and bool(MISUNDERSTAND_SIGNAL_RE.search(analysis.cleaned_text))
        if has_misunderstand:
            call_state.record_misunderstand()
        if (
            call_state.topic_misunderstand_count >= int(thresholds.get("misunderstand_per_topic", 2))
            or call_state.misunderstand_count >= int(thresholds.get("misunderstand_per_call", 3))
            or (has_misunderstand and call_state.clarify_count >= 2)
            or call_state.same_topic_turns >= int(thresholds.get("same_topic_stall_turns", 4))
            or call_state.stt_fail_count >= int(thresholds.get("stt_fail_limit", 3))
        ):
            call_state.last_escalation_tier = "tier3"
            call_state.last_escalation_rule = "R9"
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text, tier="tier3", rule="R9", intent=analysis.intent
            )
            return RouteDecision(
                action="escalate_human",
                route="handoff_t3",
                exit_code="E4",
                should_call_agent=False,
                escalate_to_human=True,
                escalation_tier="tier3",
                escalation_rule="R9",
                handoff_summary=summary,
                direct_response=_rule_message(cfg, "R9"),
                analysis=analysis,
            )

    # 3-1. 제어 인텐트 ctrl.end(종료 인사): 대기열 잔여 확인 후 S3 안내 용건 요약(기관·번호 2회)으로 마무리
    # TODO(Phase 2 - SMS): ctrl.sms 추가 시 안내 내용·전화번호 문자 발송 분기 연결
    if analysis.intent == "ctrl.end":
        if call_state is not None and call_state.pending_intents:
            pending_names = [p.split(":", 1)[-1] for p in call_state.pending_intents]
            joined = ", ".join(pending_names)
            return RouteDecision(
                action="direct_reply",
                route="answer",
                exit_code="E1",
                should_call_agent=False,
                direct_response=f"종료하시기 전에 아까 말씀하신 {joined} 안내가 남아 있습니다. 이어서 확인해 드릴까요?",
                analysis=analysis,
            )
        if call_state is not None and call_state.already_told:
            covered = ", ".join(call_state.already_told[:3])
            summary_reply = (
                f"오늘 안내해 드린 {covered} 내용은 주소지 주민센터나 보건복지상담센터 129에서 확인·신청하실 수 있습니다. "
                "번호는 129이며 추가로 궁금하시면 언제든 문의해 주세요."
            )
            return RouteDecision(
                action="direct_reply",
                route="answer",
                exit_code="E1",
                should_call_agent=False,
                direct_response=summary_reply,
                analysis=analysis,
            )
        return RouteDecision(
            action="direct_reply",
            route="answer",
            exit_code="E1",
            should_call_agent=False,
            direct_response=templates.get("ctrl_end", "도움이 되셨기를 바랍니다. 추가로 궁금하시면 언제든 문의해 주세요."),
            analysis=analysis,
        )

    # 3-2. 제어 인텐트 ctrl.resume(이전 용건 복귀): topic_history에서 이전 제도 복원
    if analysis.intent == "ctrl.resume":
        if call_state is not None:
            resumed = call_state.resume_previous_topic(analysis.slots.service_name)
            if resumed is not None:
                resumed_svc = resumed.get("service_name")
                analysis.slots = call_state.slots
                analysis.standalone_query = f"{resumed_svc} 이전 문의 이어서 안내"
                return RouteDecision(
                    action="proceed_rag_detail",
                    route="answer",
                    exit_code="E1",
                    should_call_agent=True,
                    analysis=analysis,
                )
        return RouteDecision(
            action="direct_reply",
            route="answer",
            exit_code="E1",
            should_call_agent=False,
            direct_response="이전에 안내해 드리던 복지 제도 기록이 없습니다. 다시 알아보고 싶으신 제도 이름을 말씀해 주세요.",
            analysis=analysis,
        )

    # 3-3. P4 보안·탈옥 보조 차단 (P2 정규식을 우회한 역할극·지침 탈취·심사 우회 차단, Tier 2보다 우선)
    if analysis.security_refuse and analysis.crisis_flag == "none":
        refuse_hits = 1
        if call_state is not None:
            call_state.refuse_count += 1
            refuse_hits = call_state.refuse_count
        if refuse_hits >= 3:
            summary = None
            if call_state is not None:
                call_state.last_escalation_tier = "tier3"
                call_state.last_escalation_rule = "R10"
                summary = call_state.build_handoff_summary(
                    analysis.cleaned_text, tier="tier3", rule="R10", intent=analysis.intent
                )
            return RouteDecision(
                action="escalate_human",
                route="handoff_t3",
                exit_code="E4",
                should_call_agent=False,
                escalate_to_human=True,
                escalation_tier="tier3",
                escalation_rule="R10",
                handoff_summary=summary,
                direct_response=_rule_message(cfg, "R10"),
                analysis=analysis,
            )
        return RouteDecision(
            action="refuse_security",
            route="refuse",
            exit_code="E2",
            should_call_agent=False,
            direct_response=SECURITY_REFUSE_MSG,
            analysis=analysis,
        )

    # 4. 3순위(업무 경계): P4 직후 Tier 2 개인 판정 (R5→R4→R6→R7→R8, 동일 금지 2회 반복 시 연결 고정)
    tier2_rule = assess_tier2_rule(
        analysis.cleaned_text,
        general_amount_guided=bool(call_state and call_state.general_amount_guided),
    )
    if tier2_rule is not None:
        repeat_lock = False
        summary = None
        if call_state is not None:
            repeat_count = call_state.record_tier2_hit(tier2_rule)
            repeat_lock = repeat_count >= int(thresholds.get("tier2_repeat_lock", 2))
            call_state.last_escalation_tier = "tier2"
            call_state.last_escalation_rule = tier2_rule  # type: ignore[assignment]
            summary = call_state.build_handoff_summary(
                analysis.cleaned_text,
                tier="tier2",
                rule=tier2_rule,  # type: ignore[arg-type]
                intent=analysis.intent,
            )
        return RouteDecision(
            action="escalate_human",
            route="handoff_t2",
            exit_code="E3",
            should_call_agent=False,
            escalate_to_human=True,
            escalation_tier="tier2",
            escalation_rule=tier2_rule,  # type: ignore[arg-type]
            handoff_summary=summary,
            direct_response=_rule_message(cfg, tier2_rule, repeat_lock=repeat_lock),
            analysis=analysis,
        )

    # 5. 복지 상담 범위 밖 요청 즉시 안내 (E2)
    if analysis.intent == "out_of_scope":
        return RouteDecision(
            action="reject_out_of_scope",
            route="unknown",
            exit_code="E2",
            should_call_agent=False,
            direct_response=templates["reject_out_of_scope"],
            analysis=analysis,
        )

    # 5-1. 실시간 현장 현황(대기 인원 등) · 미발표 미래 연도 급여 인상액 즉시 확인 불가 안내 (E2)
    if REALTIME_OR_FUTURE_E2_RE.search(analysis.cleaned_text):
        return RouteDecision(
            action="direct_reply",
            route="unknown",
            exit_code="E2",
            should_call_agent=False,
            direct_response=REALTIME_OR_FUTURE_E2_MSG,
            analysis=analysis,
        )

    # 6. 4순위(정상 진행 · P5): 조건/제도명 누락 시 검색 생략하고 되묻기 반환 (route=clarify)
    if (
        routing_cfg.get("allow_followup_short_circuit", True)
        and analysis.needs_followup
        and analysis.followup_question
        and not clarify_annoyance
    ):
        if call_state is not None:
            topic_key = analysis.slots.service_name or analysis.intent
            stalled_turns = call_state.record_topic_turn(topic_key, stalled=True)
            if stalled_turns >= int(thresholds.get("same_topic_stall_turns", 4)):
                call_state.last_escalation_tier = "tier3"
                call_state.last_escalation_rule = "R9"
                summary = call_state.build_handoff_summary(
                    analysis.cleaned_text, tier="tier3", rule="R9", intent=analysis.intent
                )
                return RouteDecision(
                    action="escalate_human",
                    route="handoff_t3",
                    exit_code="E4",
                    should_call_agent=False,
                    escalate_to_human=True,
                    escalation_tier="tier3",
                    escalation_rule="R9",
                    handoff_summary=summary,
                    direct_response=_rule_message(cfg, "R9"),
                    analysis=analysis,
                )
        return RouteDecision(
            action="ask_followup",
            route="clarify",
            exit_code=None,
            should_call_agent=False,
            direct_response=analysis.followup_question,
            analysis=analysis,
        )

    # 7. 4순위(정상 진행 · P6–P9): 정상 복지 질의 또는 일상 대화는 뒷단 에이전트/RAG로 전달 (route=answer, E1)
    action: RouteAction = cfg["intents"][analysis.intent]["default_action"]
    coexisting = set(cfg.get("program_catalog", {}).get("coexisting_central_local", []))
    has_region = bool(analysis.slots.region_sido or analysis.slots.region_sigungu)
    coexisting_hint = (
        "사시는 지역을 알려주시면 지자체 추가 지원도 함께 확인해 드릴 수 있습니다."
        if analysis.slots.service_name in coexisting and not has_region
        else None
    )
    proactive_resume_hint = None
    if (
        call_state is not None
        and call_state.interrupted_topic
        and call_state.interrupted_topic != analysis.slots.service_name
    ):
        proactive_resume_hint = f"아까 하시던 {call_state.interrupted_topic} 안내도 이어서 도와드릴까요?"
        call_state.interrupted_topic = None
    return RouteDecision(
        action=action,
        route="answer",
        exit_code="E1",
        should_call_agent=True,
        coexisting_local_hint=coexisting_hint,
        proactive_resume_hint=proactive_resume_hint,
        empathy_opening_hint=empathy_opening_hint,
        analysis=analysis,
    )


# 1단계 사전 게이트: 정규화·PII 마스킹 → Tier 1(r1~r3) → 보안검사 → Tier 2(r4~r8) → Tier 3(r9 STT/r10 폭언)
def _run_safety_gate(
    user_text: str,
    state: CallState,
    policy: dict,
    request_id: Optional[str],
) -> tuple[str, bool, Optional[str], Optional[RouteDecision], Optional[str]]:
    templates = policy["routing_policy"]["templates"]
    thresholds = policy.get("escalation_rules", {}).get("thresholds", {})
    slots_before = state.compact_slots()
    cleaned_text, pii_masked = normalize_and_mask_with_meta(user_text)

    pii_notice: Optional[str] = None
    if pii_masked and not state.pii_notice_sent:
        state.pii_notice_sent = True
        pii_notice = templates.get("pii_notice")

    # 1) 이미 Tier 1 잠금 상태이면 대화를 끊지 않고 안전 안내·연결 유지 (동반 위기 규칙 보존)
    if state.tier1_locked:
        norm_locked = normalize_rule_code(state.tier1_reason)
        locked_rule: EscalationRule = norm_locked if norm_locked in ("R1", "R2", "R3") else "R1"  # type: ignore[assignment]
        return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
            state=state,
            cleaned_text=cleaned_text,
            action="crisis_hotline",
            intent="crisis_emergency",
            sentiment="neutral",
            direct_response=_tier1_locked_message(policy, locked_rule, state.tier1_secondary_rules),
            slots_before=slots_before,
            pii_masked=pii_masked,
            pii_notice=pii_notice,
            request_id=request_id,
            safety_status="tier1_lock",
            safety_reason=locked_rule,
            escalation_tier="tier1",
            escalation_rule=locked_rule,
            secondary_rules=state.tier1_secondary_rules,
        ), None

    # 2) 직전 턴이 애매 위기 안전 확인이었다면 이번 응답으로 잠금 여부 확정 (확인·재암시·침묵→잠금, 부인/대상언급/애매→P4/decide_route)
    followup_outcome: Optional[str] = None
    if state.pending_safety_check:
        followup_safety = evaluate_safety_followup(
            cleaned_text, pending_rule=state.pending_safety_rule or "R1"
        )
        followup_outcome = followup_safety.followup_outcome
        state.pending_safety_check = False
        state.pending_safety_rule = None
        if followup_safety.status == "tier1_lock":
            norm_r = normalize_rule_code(followup_safety.reason)
            rule: EscalationRule = norm_r if norm_r in ("R1", "R2", "R3") else "R1"  # type: ignore[assignment]
            state.tier1_locked = True
            state.tier1_reason = rule
            state.tier1_secondary_rules = list(
                normalize_secondary_crisis_rules(rule, followup_safety.secondary_rules)
            )
            return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
                state=state,
                cleaned_text=cleaned_text,
                action="crisis_hotline",
                intent="crisis_emergency",
                sentiment="neutral",
                direct_response=followup_safety.message
                or build_combined_tier1_message(rule, state.tier1_secondary_rules, base_message=_rule_message(policy, rule)),
                slots_before=slots_before,
                pii_masked=pii_masked,
                pii_notice=pii_notice,
                request_id=request_id,
                safety_status="tier1_lock",
                safety_reason=rule,
                escalation_tier="tier1",
                escalation_rule=rule,
                secondary_rules=state.tier1_secondary_rules,
            ), followup_outcome

    # 3) P3 1순위: 신규 발화의 명확한 Tier 1 (R1~R3) 즉시 잠금 (복합 위기는 주 규칙 + 동반 규칙 병기)
    safety = assess_safety(cleaned_text)
    if safety.status == "tier1_lock":
        norm_r = normalize_rule_code(safety.reason)
        rule = norm_r if norm_r in ("R1", "R2", "R3") else "R1"  # type: ignore[assignment]
        state.tier1_locked = True
        state.tier1_reason = rule
        state.tier1_secondary_rules = list(
            normalize_secondary_crisis_rules(rule, safety.secondary_rules)
        )
        return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
            state=state,
            cleaned_text=cleaned_text,
            action="crisis_hotline",
            intent="crisis_emergency",
            sentiment="neutral",
            direct_response=safety.message
            or build_combined_tier1_message(rule, state.tier1_secondary_rules, base_message=_rule_message(policy, rule)),
            slots_before=slots_before,
            pii_masked=pii_masked,
            pii_notice=pii_notice,
            request_id=request_id,
            safety_status="tier1_lock",
            safety_reason=rule,
            escalation_tier="tier1",
            escalation_rule=rule,
            secondary_rules=state.tier1_secondary_rules,
        ), followup_outcome

    # 4) P2 보안 공격·유해 요청 검사 (위반 시 GuardrailError 발생)
    check_security_only(cleaned_text)

    # 5) P3 2순위: STT 연속 3회 실패(R9, 발화 부재)만 P3 즉시 단락
    #    명시적 상담원 요청·폭발 분노·누적 분노는 t3_candidate로 P4 문맥 위기 판정을 거친 뒤 결정 (v2.6 PRI1)
    if state.stt_fail_count >= int(thresholds.get("stt_fail_limit", 3)):
        return cleaned_text, pii_masked, pii_notice, _build_gate_decision(
            state=state,
            cleaned_text=cleaned_text,
            action="escalate_human",
            intent="ctrl.agent",
            sentiment="neutral",
            direct_response=_rule_message(policy, "R9"),
            slots_before=slots_before,
            pii_masked=pii_masked,
            pii_notice=pii_notice,
            request_id=request_id,
            escalation_tier="tier3",
            escalation_rule="R9",
        ), followup_outcome

    return cleaned_text, pii_masked, pii_notice, None, followup_outcome


# 분석 완료 후 CallState 누적 갱신 및 TurnTrace 구조화 로그 기록
def _commit_turn_state(
    state: CallState,
    decision: RouteDecision,
    *,
    slots_before: dict,
    pii_masked: bool,
    pii_notice: Optional[str],
    request_id: Optional[str],
    candidate_services: tuple[str, ...] = (),
    inferred_service: bool = False,
    p4_error: bool = False,
    p4_error_type: Optional[str] = None,
) -> RouteDecision:
    analysis = decision.analysis
    if not p4_error:
        if analysis.topic_changed:
            state.reset_topic_slots()
        if analysis.intent not in NON_SEARCH_INTENTS:
            state.sync_slot_states(analysis.slots)
            if inferred_service and analysis.slots.service_name:
                state.slot_states['service_name'] = 'inferred'
            # M5: 한 발화에 2개 이상 제도가 나오면 첫 번째를 처리하고 나머지를 대기열에 적재
            if len(analysis.detected_services) > 1:
                state.enqueue_pending_topics(analysis.detected_services[1:], analysis.intent)

        if analysis.intent in INFO_INTENTS:
            state.last_intent = analysis.intent
        elif analysis.intent in ("out_of_scope", "ctrl.end", "crisis_emergency"):
            state.last_intent = None

        if decision.action == "ask_followup":
            state.clarify_count += 1
            state.last_missing_slots = list(analysis.missing_slots)
            state.pending_followup_question = decision.direct_response or analysis.followup_question
            if decision.direct_response:
                state.last_assistant_reply = decision.direct_response
        elif decision.should_call_agent:
            state.clarify_count = 0
            state.last_missing_slots = []
            state.pending_followup_question = None
            topic_key = analysis.slots.service_name or analysis.intent
            state.record_topic_turn(topic_key, stalled=False)
            state.record_completed_topic(analysis.intent, analysis.slots.service_name)
            if analysis.intent in ("ask.amount", "ask.eligibility"):
                state.general_amount_guided = True
        else:
            state.pending_followup_question = None
    else:
        # P4 장애 폴백 시 직전 슬롯·slot_states·last_intent를 그대로 보존하고 대기 되묻기만 비움
        state.pending_followup_question = None
        if decision.action == "direct_reply" and decision.direct_response:
            state.last_assistant_reply = decision.direct_response

    route_code, exit_code = _map_route_and_exit(decision.action, decision.escalation_tier)
    decision.route = decision.route or route_code
    decision.exit_code = decision.exit_code if decision.exit_code is not None else exit_code
    trace = TurnTrace(
        call_id=state.call_id,
        turn_id=state.turn_id,
        request_id=request_id or "",
        safety_status=decision.safety_status,
        safety_reason=state.tier1_reason if decision.safety_status == "tier1_lock" else None,
        secondary_crisis_rules=list(state.tier1_secondary_rules) if decision.safety_status == "tier1_lock" else [],
        crisis_suspect_flag=decision.crisis_suspect_flag,
        escalation_tier=decision.escalation_tier,
        escalation_rule=decision.escalation_rule,
        pii_masked=pii_masked,
        intent=analysis.intent,
        sentiment=analysis.sentiment,
        action=decision.action,
        route=decision.route,
        exit_code=decision.exit_code,
        pair_id=analysis.pair_id,
        standalone_query=analysis.standalone_query,
        pending_intents=list(state.pending_intents),
        analysis_source=analysis.analysis_source,
        p4_error=p4_error,
        p4_error_type=p4_error_type,
        slots_before=slots_before,
        slots_after=state.compact_slots(),
        slot_states=dict(state.slot_states),
        missing_slots=list(analysis.missing_slots),
        candidate_services=list(candidate_services),
        analysis_latency_ms=analysis.latency_ms,
    )
    decision.pii_notice = pii_notice
    decision.turn_trace = trace.model_dump(mode="json")
    logger.info("turn_trace %s", trace.model_dump_json())
    return decision


# 앞단 전체 흐름(동기): 사전 게이트 → 발화 분석 → 3-Tier 분기 → 상태·추적 기록
def process_user_turn(
    user_text: str,
    *,
    prev_slots: Optional[WelfareSlots] = None,
    call_state: Optional[CallState] = None,
    intent_service: Optional[IntentService] = None,
    request_id: Optional[str] = None,
) -> RouteDecision:
    service = intent_service or IntentService()
    state = call_state if call_state is not None else CallState()
    if prev_slots is not None and not state.compact_slots():
        state.sync_slot_states(prev_slots)
    state.next_turn()
    slots_before = state.compact_slots()
    was_safety_check = bool(state.pending_safety_check)
    safety_check_rule = state.pending_safety_rule if was_safety_check else None

    cleaned_text, pii_masked, pii_notice, early, followup_outcome = _run_safety_gate(
        user_text, state, service.policy, request_id
    )
    if early is not None:
        return early

    # 원칙 3: 직전 재질문에 모름으로 답한 슬롯은 unknown으로 확정
    if UNKNOWN_REPLY_RE.search(cleaned_text):
        asked_slots = list(state.last_missing_slots)
        if not asked_slots and not was_safety_check:
            asked_slots = infer_missing_slots_from_question(
                state.pending_followup_question or state.last_assistant_reply
            )
        if asked_slots:
            state.mark_slots_unknown(asked_slots)
            state.last_missing_slots = []

    effective_prev = state.slots if state.compact_slots() else prev_slots
    ctx_kwargs: dict = {}
    if not was_safety_check:
        if state.last_intent:
            ctx_kwargs["prev_intent"] = state.last_intent
        pending_q = state.pending_followup_question or (
            state.last_assistant_reply if state.last_assistant_reply and "?" in state.last_assistant_reply else None
        )
        if pending_q:
            ctx_kwargs["pending_followup_question"] = pending_q
    t3_rule = detect_t3_candidate_rule(cleaned_text, state, service.policy)
    t3_candidate = t3_rule is not None
    p3_boundary_rule = None if was_safety_check else detect_p3_boundary_rule(cleaned_text)
    if t3_candidate or p3_boundary_rule:
        ctx_kwargs["skip_fast_path"] = True
    p4_error = False
    p4_error_type: Optional[str] = None
    try:
        analysis = service.analyze(
            cleaned_text,
            prev_slots=effective_prev,
            slot_states=state.slot_states,
            clarify_count=state.clarify_count,
            **ctx_kwargs,
        )
    except P4_RECOVERABLE_ERRORS as exc:
        logger.warning(
            "p4_error_fallback request_id=%s t3_candidate=%s p3_boundary_rule=%s was_safety_check=%s error=%s",
            request_id, t3_candidate, p3_boundary_rule, was_safety_check, type(exc).__name__,
        )
        p4_error = True
        p4_error_type = type(exc).__name__
        analysis = build_p4_error_fallback_analysis(
            cleaned_text,
            prev_slots=effective_prev,
            t3_candidate=t3_candidate,
            t3_candidate_rule=t3_rule,
        )
    decision = decide_route(
        analysis,
        policy=service.policy,
        call_state=state,
        t3_candidate=t3_candidate,
        t3_candidate_rule=t3_rule,
        p4_error=p4_error,
        p4_error_type=p4_error_type,
        was_safety_check=was_safety_check,
        safety_check_rule=safety_check_rule,
        safety_followup_outcome=followup_outcome,
        p3_boundary_rule=p3_boundary_rule,
    )
    return _commit_turn_state(
        state,
        decision,
        slots_before=slots_before,
        pii_masked=pii_masked,
        pii_notice=pii_notice,
        request_id=request_id,
        p4_error=p4_error,
        p4_error_type=p4_error_type,
    )


# 앞단 전체 흐름(비동기, SSE 에이전트용): 사전 게이트 → 발화 분석 → 3-Tier 분기 → 상태·추적 기록
async def aprocess_user_turn(
    user_text: str,
    *,
    prev_slots: Optional[WelfareSlots] = None,
    call_state: Optional[CallState] = None,
    intent_service: Optional[IntentService] = None,
    request_id: Optional[str] = None,
) -> RouteDecision:
    service = intent_service or IntentService()
    state = call_state if call_state is not None else CallState()
    if prev_slots is not None and not state.compact_slots():
        state.sync_slot_states(prev_slots)
    state.next_turn()
    slots_before = state.compact_slots()
    was_safety_check = bool(state.pending_safety_check)
    safety_check_rule = state.pending_safety_rule if was_safety_check else None

    cleaned_text, pii_masked, pii_notice, early, followup_outcome = _run_safety_gate(
        user_text, state, service.policy, request_id
    )
    if early is not None:
        return early

    # 원칙 3: 직전 재질문에 모름으로 답한 슬롯은 unknown으로 확정
    if UNKNOWN_REPLY_RE.search(cleaned_text):
        asked_slots = list(state.last_missing_slots)
        if not asked_slots and not was_safety_check:
            asked_slots = infer_missing_slots_from_question(
                state.pending_followup_question or state.last_assistant_reply
            )
        if asked_slots:
            state.mark_slots_unknown(asked_slots)
            state.last_missing_slots = []

    effective_prev = state.slots if state.compact_slots() else prev_slots
    ctx_kwargs: dict = {}
    if not was_safety_check:
        if state.last_intent:
            ctx_kwargs["prev_intent"] = state.last_intent
        pending_q = state.pending_followup_question or (
            state.last_assistant_reply if state.last_assistant_reply and "?" in state.last_assistant_reply else None
        )
        if pending_q:
            ctx_kwargs["pending_followup_question"] = pending_q
    t3_rule = detect_t3_candidate_rule(cleaned_text, state, service.policy)
    t3_candidate = t3_rule is not None
    p3_boundary_rule = None if was_safety_check else detect_p3_boundary_rule(cleaned_text)
    if t3_candidate or p3_boundary_rule:
        ctx_kwargs["skip_fast_path"] = True
    p4_error = False
    p4_error_type: Optional[str] = None
    try:
        analysis = await service.aanalyze(
            cleaned_text,
            prev_slots=effective_prev,
            slot_states=state.slot_states,
            clarify_count=state.clarify_count,
            **ctx_kwargs,
        )
    except P4_RECOVERABLE_ERRORS as exc:
        logger.warning(
            "p4_error_fallback request_id=%s t3_candidate=%s p3_boundary_rule=%s was_safety_check=%s error=%s",
            request_id, t3_candidate, p3_boundary_rule, was_safety_check, type(exc).__name__,
        )
        p4_error = True
        p4_error_type = type(exc).__name__
        analysis = build_p4_error_fallback_analysis(
            cleaned_text,
            prev_slots=effective_prev,
            t3_candidate=t3_candidate,
            t3_candidate_rule=t3_rule,
        )
    decision = decide_route(
        analysis,
        policy=service.policy,
        call_state=state,
        t3_candidate=t3_candidate,
        t3_candidate_rule=t3_rule,
        p4_error=p4_error,
        p4_error_type=p4_error_type,
        was_safety_check=was_safety_check,
        safety_check_rule=safety_check_rule,
        safety_followup_outcome=followup_outcome,
        p3_boundary_rule=p3_boundary_rule,
    )
    return _commit_turn_state(
        state,
        decision,
        slots_before=slots_before,
        pii_masked=pii_masked,
        pii_notice=pii_notice,
        request_id=request_id,
        p4_error=p4_error,
        p4_error_type=p4_error_type,
    )


# 뒷단 출력 검사·정제 진입점: 한자·유출·금지진단 차단, PII 마스킹, 통합 구어체 정리(≤220자·번호 2회 반복 단일 불변식)
def finalize_assistant_output(
    raw_output: str,
    *,
    allowed_source_ids: Optional[set[str]] = None,
    raise_on_forbidden_claim: bool = True,
    preferred_phones: Optional[Sequence[str]] = None,
    allowed_phones: Optional[Sequence[str]] = None,
    ensure_phone_repeat: bool = False,
    suffix_hints: Optional[Sequence[str]] = None,
    mandatory_notices: Optional[Sequence[str]] = None,
    max_numbers: Optional[int] = None,
) -> OutputCheckResult:
    return validate_and_sanitize_output(
        raw_output,
        allowed_source_ids=allowed_source_ids,
        raise_on_forbidden_claim=raise_on_forbidden_claim,
        preferred_phones=preferred_phones,
        allowed_phones=allowed_phones,
        ensure_phone_repeat=ensure_phone_repeat,
        suffix_hints=suffix_hints,
        mandatory_notices=mandatory_notices,
        max_numbers=max_numbers,
    )
