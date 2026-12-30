"""LangGraph 복지 상담 멀티 노드 공용 상태(`CounselState`) 및 턴 실행 컨텍스트(`TurnContext`).

- `CounselState`: 노드 간 전달되는 표준 상태 계약 (팀원별 에이전트 분리 개발 및 향후 체크포인터 직결 호환).
- `TurnContext`: 한 턴 실행 시 주입되는 비직렬화 컨텍스트(원문 발화, 요청 ID, CallState 참조, 계측기 등).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from app.schemas.call_state import CallState
from app.schemas.intent import IntentAnalysisResult, RouteDecision, WelfareSlots
from app.services.metrics import Meter


class CounselState(TypedDict, total=False):
    # P2+P3 가드레일 결과
    cleaned_text: str
    pii_masked: bool
    pii_notice: str | None
    slots_before: dict[str, Any]
    blocked: bool
    early_decision: RouteDecision | None
    was_safety_check: bool
    safety_check_rule: str | None
    safety_followup_outcome: str | None
    p3_boundary_rule: str | None
    t3_candidate: bool
    t3_candidate_rule: str | None
    p4_error: bool
    p4_error_type: str | None

    # P4 발화 분석 · P5 라우팅 결과
    analysis: IntentAnalysisResult | None
    decision: RouteDecision | None
    context_resolution: str

    # P6 선응답 · P7 RAG 근거 검색 결과
    ack_text: str | None
    db_hits: list[dict[str, Any]]
    allowed_source_ids: set[str] | None
    retrieval_failure: str

    # P8 생성 · P9 출력 검수 결과
    effective_system_prompt: str
    raw_answer: str
    streamed_parts: list[str]
    final_answer: str
    output_warnings: list[str]
    error_code: str | None


@dataclass
class TurnContext:
    question: str
    request_id: str
    meter: Meter
    history: Sequence[tuple[str, str]] = ()
    prev_slots: WelfareSlots | None = None
    call_state: CallState | None = None
    call_mode: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def initial_state() -> CounselState:
    return {
        "cleaned_text": "",
        "pii_masked": False,
        "pii_notice": None,
        "blocked": False,
        "early_decision": None,
        "was_safety_check": False,
        "safety_check_rule": None,
        "safety_followup_outcome": None,
        "p3_boundary_rule": None,
        "t3_candidate": False,
        "t3_candidate_rule": None,
        "p4_error": False,
        "p4_error_type": None,
        "analysis": None,
        "decision": None,
        "ack_text": None,
        "db_hits": [],
        "allowed_source_ids": None,
        "effective_system_prompt": "",
        "raw_answer": "",
        "streamed_parts": [],
        "final_answer": "",
        "output_warnings": [],
        "error_code": None,
    }
