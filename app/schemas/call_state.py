"""대화(통화) 단위 누적 상태(`CallState`) 및 턴 추적 로그(`TurnTrace`) 스키마.

설계 원칙 2(통화 단위 누적 판단), 3(이미 들었거나 모름 확정 슬롯 재질문 금지),
7(모든 단계와 중간 턴의 기록·채점)을 지원하는 Pydantic 모델이다.
- `CallState.to_metadata()` / `from_metadata()`로 DB `conversations.metadata`(JSONB)와 연동할 수 있다.
- `TurnTrace`는 턴별 안전 판정·의도·감정·슬롯 전이·출력 경고·지연 시간을 구조화해 골든셋 1:1 검증에 사용한다.
"""

from __future__ import annotations

from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.intent import WelfareSlots

SlotStatus = Literal["explicit", "inferred", "unknown", "unverified"]
SafetyStatus = Literal["safe", "safety_check", "tier1_lock"]
EscalationTier = Literal["tier1", "tier2", "tier3"]
EscalationRule = Literal["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10"]
CrisisRule = Literal["R1", "R2", "R3"]
CrisisFlag = Literal["none", "ambiguous_check", "clear_crisis"]
RouteType = Literal[
    "handoff_t1",
    "handoff_t2",
    "handoff_t3",
    "safety_check",
    "clarify",
    "answer",
    "unknown",
    "refuse",
]
ExitCode = Literal["E1", "E2", "E3", "E4", "E5"]
CALLER_ROLE_CODES = {
    "본인": "U1",
    "가족·대리인": "U2",
    "조력자": "U3",
}


# v2.2/v2.3 대문자 규칙 코드 정규화 (기존 소문자 r1~r10 호환)
def normalize_rule_code(rule: Optional[str]) -> Optional[str]:
    if not rule:
        return None
    upper = rule.strip().upper()
    if upper in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10"):
        return upper
    return None

# 슬롯 별칭을 내부 표준 키로 통일하기 위한 매핑
SLOT_KEY_ALIASES = {
    "region": "region",
    "region_sido": "region",
    "region_sigungu": "region",
    "target.sigungu": "region",
    "시도": "region",
    "시군구": "region",
    "지역": "region",
    "age": "age",
    "age_band": "age",
    "target.age_band": "age",
    "나이": "age",
    "연령": "age",
    "life_cycle": "life_cycle",
    "생애주기": "life_cycle",
    "household_type": "household_type",
    "target.household": "household_type",
    "가구상황": "household_type",
    "가구": "household_type",
    "benefit_status": "benefit_status",
    "target.benefit_status": "benefit_status",
    "수급자격": "benefit_status",
    "housing_tenure": "housing_tenure",
    "target.housing_tenure": "housing_tenure",
    "주거형태": "housing_tenure",
    "ltc_grade": "ltc_grade",
    "target.ltc_grade": "ltc_grade",
    "장기요양등급": "ltc_grade",
    "dementia_dx": "dementia_dx",
    "target.dementia_dx": "dementia_dx",
    "치매진단": "dementia_dx",
    "disability_reg": "disability_reg",
    "target.disability_reg": "disability_reg",
    "장애등록": "disability_reg",
    "caller_role": "caller_role",
    "interest_theme": "interest_theme",
    "관심주제": "interest_theme",
    "분야": "interest_theme",
    "utility_type": "utility_type",
    "요금종류": "utility_type",
    "service_name": "service_name",
    "program": "service_name",
    "제도명": "service_name",
    "사업명": "service_name",
}


# 슬롯 이름을 표준 상태 키로 정규화
def normalize_slot_key(name: str) -> str:
    cleaned = name.strip()
    return SLOT_KEY_ALIASES.get(cleaned, cleaned)


# 턴 단위 판정·슬롯 전이·출력 경고·지연 시간을 담는 구조화 추적 레코드
class TurnTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    turn_id: int
    request_id: str = ""
    safety_status: SafetyStatus = "safe"
    safety_reason: Optional[str] = None
    secondary_crisis_rules: list[CrisisRule] = Field(default_factory=list)
    crisis_suspect_flag: bool = False
    escalation_tier: Optional[EscalationTier] = None
    escalation_rule: Optional[EscalationRule] = None
    pii_masked: bool = False
    intent: Optional[str] = None
    sentiment: Optional[str] = None
    action: str = ""
    route: Optional[RouteType] = None
    exit_code: Optional[ExitCode] = None
    pair_id: Optional[str] = None
    standalone_query: Optional[str] = None
    pending_intents: list[str] = Field(default_factory=list)
    analysis_source: Optional[str] = None
    p4_error: bool = False
    p4_error_type: Optional[str] = None
    slots_before: dict = Field(default_factory=dict)
    slots_after: dict = Field(default_factory=dict)
    slot_states: dict[str, SlotStatus] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    candidate_services: list[str] = Field(default_factory=list)
    output_warnings: list[str] = Field(default_factory=list)
    analysis_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


# 한 통화(대화 세션) 전체의 안전 잠금·감정·실패·슬롯 상태를 누적 관리하는 상태 모델
class ServiceChoices(BaseModel):
    turn_id: int
    intent: Literal["ask.amount", "ask.eligibility"]
    names: list[str]


class CallState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(default_factory=lambda: str(uuid4()))
    turn_id: int = 0
    tier1_locked: bool = False
    tier1_reason: Optional[str] = None
    tier1_secondary_rules: list[CrisisRule] = Field(default_factory=list)
    pending_safety_check: bool = False
    pending_safety_rule: Optional[CrisisRule] = None
    safety_check_repeat_count: int = 0
    crisis_flag: Optional[CrisisFlag] = None
    general_amount_guided: bool = False
    pii_notice_sent: bool = False
    anger_count: int = 0
    misunderstand_count: int = 0
    topic_misunderstand_count: int = 0
    same_topic_turns: int = 0
    stt_fail_count: int = 0
    p4_error_count: int = 0
    refuse_count: int = 0
    last_topic_key: Optional[str] = None
    last_filler_id: Optional[str] = None
    tier2_repeat_counts: dict[str, int] = Field(default_factory=dict)
    last_escalation_tier: Optional[EscalationTier] = None
    last_escalation_rule: Optional[EscalationRule] = None
    clarify_count: int = 0
    last_missing_slots: list[str] = Field(default_factory=list)
    last_intent: Optional[str] = None
    pending_followup_question: Optional[str] = None
    service_choices: ServiceChoices | None = None
    slots: WelfareSlots = Field(default_factory=WelfareSlots)
    slot_states: dict[str, SlotStatus] = Field(default_factory=dict)
    pending_intents: list[str] = Field(default_factory=list)
    interrupted_topic: Optional[str] = None
    intents_done: list[str] = Field(default_factory=list)
    already_told: list[str] = Field(default_factory=list)
    topic_history: list[dict] = Field(default_factory=list)
    last_assistant_reply: Optional[str] = None

    @field_validator("tier1_reason", "pending_safety_rule", "last_escalation_rule", mode="before")
    @classmethod
    def _normalize_rules(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return normalize_rule_code(value) or value

    # 새 턴 시작 시 턴 번호를 1 증가시켜 반환
    def next_turn(self) -> int:
        self.turn_id += 1
        if self.service_choices and self.service_choices.turn_id != self.turn_id - 1:
            self.service_choices = None
        return self.turn_id

    # 값이 채워진 슬롯만 간결한 dict로 반환
    def compact_slots(self) -> dict:
        return {k: v for k, v in self.slots.model_dump().items() if v not in (None, [])}

    # 병합된 슬롯에서 값이 확보된 항목을 slot_states에 반영
    def sync_slot_states(
        self, new_slots: WelfareSlots, *, source: SlotStatus = "explicit"
    ) -> None:
        self.slots = new_slots
        d = new_slots.model_dump()
        if d.get("region_sido") or d.get("region_sigungu"):
            self.slot_states["region"] = source
        if d.get("region_sido"):
            self.slot_states["region_sido"] = source
        if d.get("region_sigungu"):
            self.slot_states["region_sigungu"] = source
        if d.get("age") is not None:
            self.slot_states["age"] = source
            if d.get("life_cycle"):
                self.slot_states.setdefault("life_cycle", "inferred")
        elif d.get("life_cycle"):
            self.slot_states["life_cycle"] = source
        if d.get("household_type"):
            self.slot_states["household_type"] = source
        if d.get("benefit_status"):
            self.slot_states["benefit_status"] = source
        if d.get("housing_tenure"):
            self.slot_states["housing_tenure"] = source
        if d.get("ltc_grade"):
            self.slot_states["ltc_grade"] = source
        if d.get("dementia_dx"):
            self.slot_states["dementia_dx"] = source
        if d.get("disability_reg"):
            self.slot_states["disability_reg"] = source
        if d.get("caller_role"):
            self.slot_states["caller_role"] = source
        if d.get("interest_theme"):
            self.slot_states["interest_theme"] = source
        if d.get("utility_type"):
            self.slot_states["utility_type"] = source
        if d.get("service_name"):
            self.slot_states["service_name"] = source

    # 새 복지 주제로 전환 시 대상자 프로필은 유지하고 용건 슬롯·재질문·대화 정체 카운트만 초기화
    def reset_topic_slots(self) -> None:
        self.service_choices = None
        self.slots = self.slots.model_copy(
            update={
                "service_name": None,
                "utility_type": None,
                "interest_theme": [],
                "query_keywords": [],
            }
        )
        for key in ("service_name", "utility_type", "interest_theme"):
            self.slot_states.pop(key, None)
        self.clarify_count = 0
        self.last_missing_slots = []
        self.pending_followup_question = None
        self.topic_misunderstand_count = 0
        self.same_topic_turns = 0
        self.general_amount_guided = False

    # 사용자가 모른다고 답한 슬롯을 unknown으로 확정해 재질문을 차단
    def mark_slots_unknown(self, slot_names: list[str]) -> None:
        for raw_name in slot_names:
            key = normalize_slot_key(raw_name)
            if self.slot_states.get(key) not in ("explicit", "inferred"):
                self.slot_states[key] = "unknown"

    # 해당 슬롯이 이미 확보되었거나 모름으로 확정되어 다시 물을 필요가 없는지 판별
    def is_slot_resolved(self, slot_name: str) -> bool:
        key = normalize_slot_key(slot_name)
        return self.slot_states.get(key) in ("explicit", "inferred", "unknown")

    # Tier 2 금지 요청(R4~R8)의 반복 횟수를 누적해 반환 (2회 도달 시 이관 고정 판별)
    def record_tier2_hit(self, rule: str) -> int:
        key = normalize_rule_code(rule) or rule
        self.tier2_repeat_counts[key] = self.tier2_repeat_counts.get(key, 0) + 1
        return self.tier2_repeat_counts[key]

    # 이해 실패 횟수를 용건별·통화 전체 기준으로 누적해 반환 (R9: 용건당 2회 / 전체 3회)
    def record_misunderstand(self) -> tuple[int, int]:
        self.topic_misunderstand_count += 1
        self.misunderstand_count += 1
        return self.topic_misunderstand_count, self.misunderstand_count

    # 동일 용건 대화 정체 턴 수를 갱신 (주제가 바뀌거나 검색 진행 시 초기화, R9: 4턴 대화 정체 이관)
    def record_topic_turn(self, topic_key: Optional[str], *, stalled: bool) -> int:
        if topic_key != self.last_topic_key:
            self.last_topic_key = topic_key
            self.topic_misunderstand_count = 0
            self.same_topic_turns = 1 if stalled else 0
            return self.same_topic_turns
        if stalled:
            self.same_topic_turns += 1
        else:
            self.same_topic_turns = 0
        return self.same_topic_turns

    # P4 다중 용건 분리: 한 발화에 여러 복지 제도가 언급되면 첫 번째 외 나머지를 대기열에 중복 없이 적재
    def enqueue_pending_topics(self, services: list[str], intent: str) -> None:
        for svc in services:
            entry = f"{intent}:{svc}"
            if entry not in self.pending_intents and svc not in self.already_told:
                self.pending_intents.append(entry)

    # S2 대기열 이어가기: 대기열에 남은 다음 용건을 꺼내 반환 (없으면 None)
    def pop_next_pending(self) -> Optional[str]:
        if not self.pending_intents:
            return None
        return self.pending_intents.pop(0)

    # 안내 완료 용건을 이력에 기록해 ctrl.resume 복귀 및 중복 안내 방지에 활용
    def record_completed_topic(self, intent: str, service_name: Optional[str]) -> None:
        if intent not in self.intents_done:
            self.intents_done.append(intent)
        if service_name:
            if service_name not in self.already_told:
                self.already_told.append(service_name)
            entry = {"intent": intent, "service_name": service_name}
            self.topic_history = [h for h in self.topic_history if h.get("service_name") != service_name]
            self.topic_history.append(entry)
            self.pending_intents = [p for p in self.pending_intents if not p.endswith(f":{service_name}")]

    # S2(ctrl.resume): 이전 완료 용건으로 슬롯 복원 (특정 제도명 지정 시 해당 용건 우선)
    def resume_previous_topic(self, requested_service: Optional[str] = None) -> Optional[dict]:
        if not self.topic_history:
            return None
        chosen = None
        if requested_service:
            for item in reversed(self.topic_history):
                if item.get("service_name") == requested_service:
                    chosen = item
                    break
        if chosen is None:
            chosen = self.topic_history[-1]
        self.slots = self.slots.model_copy(update={"service_name": chosen.get("service_name")})
        self.clarify_count = 0
        self.last_missing_slots = []
        return chosen

    # 5.2절: 상담원 이관 시 화면 전달용 4줄 요약 생성 (가림 처리된 PII 원문 제외)
    def build_handoff_summary(
        self,
        trigger_utterance: str,
        *,
        tier: str,
        rule: str,
        intent: Optional[str] = None,
        crisis_suspect_flag: bool = False,
        suspect_tag: Optional[str] = None,
    ) -> str:
        d = self.slots.model_dump()
        profile_parts = []
        region = " ".join(x for x in (d.get("region_sido"), d.get("region_sigungu")) if x)
        if region:
            profile_parts.append(f"지역={region}")
        if d.get("age") is not None:
            profile_parts.append(f"나이={d['age']}세({d.get('age_band') or '-'})")
        elif d.get("life_cycle"):
            profile_parts.append(f"생애주기={d['life_cycle']}")
        if d.get("household_type"):
            profile_parts.append(f"가구={','.join(d['household_type'])}")
        if d.get("benefit_status"):
            profile_parts.append(f"수급={d['benefit_status']}")
        if d.get("housing_tenure"):
            profile_parts.append(f"주거={d['housing_tenure']}")
        if d.get("disability_reg"):
            profile_parts.append(f"장애등록={d['disability_reg']}")
        profile_text = ", ".join(profile_parts) if profile_parts else "미확인"

        raw_caller = d.get("caller_role") or "본인"
        caller_code = CALLER_ROLE_CODES.get(raw_caller, "U1")
        caller = f"{raw_caller}({caller_code})" if d.get("caller_role") else "본인(U1·추정)"
        topic = d.get("service_name") or self.last_topic_key or "미정"
        pending = ", ".join(self.pending_intents) if self.pending_intents else "없음"
        told = ", ".join(self.already_told) if self.already_told else "없음"
        snippet = trigger_utterance.strip()[:80]

        flag_suffix = (
            f" · {suspect_tag or '[위기 의심]'}"
            if crisis_suspect_flag
            else (f" · {suspect_tag}" if suspect_tag else "")
        )
        companion_suffix = (
            f" · 동반위기={'+'.join(self.tier1_secondary_rules)}"
            if tier == "tier1" and self.tier1_secondary_rules
            else ""
        )
        lines = [
            f"1. [통화 {self.call_id[:8]}] 등급={tier}({rule}){companion_suffix}{flag_suffix} · 턴={self.turn_id} · 통화자={caller} · 대상자={profile_text}",
            f"2. 문의 및 유발 발화: {intent or '-'}/{topic} · 대기열={pending} · 발화=\"{snippet}\"",
            f"3. 이미 안내한 내용: {told}",
            f"4. 감정·상태·특이사항: 분노={self.anger_count} · 이해실패={self.misunderstand_count} · STT실패={self.stt_fail_count} · Tier1잠금={self.tier1_locked}",
        ]
        return "\n".join(lines)

    # v2.3 P8 2계층 기억 입력용 CallState 구조화 요약 (최근 원문 대화와 함께 P8에 전달)
    def to_p8_memory_summary(self) -> str:
        d = self.slots.model_dump()
        raw_caller = d.get("caller_role") or "본인"
        caller_code = CALLER_ROLE_CODES.get(raw_caller, "U1")
        parts = [f"통화자={raw_caller}({caller_code})"]
        region = " ".join(x for x in (d.get("region_sido"), d.get("region_sigungu")) if x)
        if region:
            parts.append(f"지역={region}")
        if d.get("age") is not None:
            parts.append(f"나이={d['age']}세({d.get('age_band') or '-'})")
        elif d.get("age_band"):
            parts.append(f"연령대={d['age_band']}")
        elif d.get("life_cycle"):
            parts.append(f"생애주기={d['life_cycle']}")
        if d.get("household_type"):
            parts.append(f"가구={','.join(d['household_type'])}")
        if d.get("benefit_status"):
            parts.append(f"수급={d['benefit_status']}")
        if d.get("housing_tenure"):
            parts.append(f"주거={d['housing_tenure']}")
        if d.get("ltc_grade"):
            parts.append(f"장기요양={d['ltc_grade']}")
        if d.get("dementia_dx"):
            parts.append(f"치매진단={d['dementia_dx']}")
        if d.get("disability_reg"):
            parts.append(f"장애등록={d['disability_reg']}")
        if d.get("service_name"):
            parts.append(f"현재제도={d['service_name']}")
        if self.already_told:
            parts.append(f"already_told(중복낭독금지)={', '.join(self.already_told)}")
        if self.pending_intents:
            parts.append(f"pending_intents={', '.join(self.pending_intents)}")
        unknowns = sorted(k for k, v in self.slot_states.items() if v == "unknown")
        if unknowns:
            parts.append(f"모름확정(재질문금지)={', '.join(unknowns)}")
        return " | ".join(parts)

    # v2.3 S4 시나리오 평가셋 채점용 expected_state 7필드 직렬화
    def to_expected_state(
        self,
        *,
        intent: Optional[str] = None,
        expected_route: Optional[RouteType] = None,
    ) -> dict:
        return {
            "intent": intent,
            "program": self.slots.service_name,
            "expected_slots": {
                "values": self.compact_slots(),
                "states": dict(self.slot_states),
            },
            "counters": {
                "stt_fail_count": self.stt_fail_count,
                "anger_count": self.anger_count,
                "misunderstand_count": self.misunderstand_count,
                "topic_misunderstand_count": self.topic_misunderstand_count,
                "clarify_count": self.clarify_count,
                "same_topic_turns": self.same_topic_turns,
            },
            "pending_intents": list(self.pending_intents),
            "already_told": list(self.already_told),
            "expected_route": expected_route,
        }

    # DB conversations.metadata(JSONB) 저장용 딕셔너리 직렬화
    def to_metadata(self) -> dict:
        return {"call_state": self.model_dump(mode="json")}

    # DB conversations.metadata(JSONB)에서 CallState 복원
    @classmethod
    def from_metadata(cls, metadata: Optional[dict]) -> "CallState":
        if not metadata or "call_state" not in metadata:
            return cls()
        return cls.model_validate(metadata["call_state"])
