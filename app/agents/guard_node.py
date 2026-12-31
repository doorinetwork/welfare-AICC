"""P2+P3 입력 가드레일 노드 (`guard_node`).

- 입력 정규화·PII 마스킹·명확 위기(R1~R3)·보안 위협·폭발 분노(R9/R10)를 LLM 호출 전 0ms 규칙으로 선판정한다.
- 차단 또는 즉시 위기·이관 판정 시 `blocked=True`로 표시하고 즉시 응답 이벤트를 송출한다.
"""

from __future__ import annotations

from typing import Any

from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime

from app.agents.state import CounselState, TurnContext
from app.guardrails import GuardrailError
from app.guardrails.input_guard import detect_p3_boundary_rule
from app.rag.debug import record_payload
from app.schemas.call_state import CallState
from app.schemas.intent import birth_year_age_question
from app.services.intent_service import IntentService
from app.services.pipeline_router import (
    UNKNOWN_REPLY_RE,
    _run_safety_gate,
    detect_t3_candidate_rule,
    infer_missing_slots_from_question,
)


def make_guard_node(intent_service: IntentService):
    async def guard_node(state: CounselState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        ctx = runtime.context
        writer = get_stream_writer()
        if ctx.call_state is None:
            ctx.call_state = CallState(call_id=ctx.request_id)
        call_state = ctx.call_state
        call_state.next_turn()
        slots_before = call_state.compact_slots()
        was_safety_check = bool(call_state.pending_safety_check)
        safety_check_rule = call_state.pending_safety_rule if was_safety_check else None
        record_payload("raw_input", "received", text=ctx.question)

        try:
            cleaned_text, pii_masked, pii_notice, early, followup_outcome = _run_safety_gate(
                ctx.question,
                call_state,
                intent_service.policy,
                ctx.request_id,
            )
        except GuardrailError as exc:
            record_payload("input_guard", "blocked", error=type(exc).__name__)
            message = str(exc)
            writer({"type": "delta", "text": message})
            writer({"type": "final", "answer": message})
            return {"blocked": True, "final_answer": message}

        record_payload(
            "input_guard", "completed", cleaned_text=cleaned_text,
            pii_masked=pii_masked, early_action=early.action if early else None,
        )
        if early is not None:
            reply = early.direct_response or ""
            writer({"type": "delta", "text": reply})
            writer({
                "type": "final",
                "answer": reply,
                "route": early.route,
                "exit_code": early.exit_code,
                "decision": early,
            })
            return {
                "cleaned_text": cleaned_text,
                "pii_masked": pii_masked,
                "pii_notice": pii_notice,
                "blocked": True,
                "early_decision": early,
                "decision": early,
                "final_answer": reply,
            }

        if age := birth_year_age_question(cleaned_text):
            reply = age.explanation
            call_state.last_assistant_reply = reply
            record_payload("age_calculation", "completed", reference_year=age.reference_year)
            writer({"type": "delta", "text": reply})
            writer({"type": "final", "answer": reply})
            return {"cleaned_text": cleaned_text, "blocked": True, "final_answer": reply}

        # 원칙 3: 직전 되묻기에 '모름'으로 답한 슬롯은 unknown 확정 처리
        if call_state is not None and UNKNOWN_REPLY_RE.search(cleaned_text):
            asked_slots = list(call_state.last_missing_slots)
            if not asked_slots and not was_safety_check:
                last_q = call_state.pending_followup_question or call_state.last_assistant_reply
                if not last_q and ctx.history:
                    for role, content in reversed(ctx.history):
                        if role == "assistant" and content.strip():
                            last_q = content.strip()
                            break
                asked_slots = infer_missing_slots_from_question(last_q)
            if asked_slots:
                call_state.mark_slots_unknown(asked_slots)
                call_state.last_missing_slots = []

        t3_rule = detect_t3_candidate_rule(cleaned_text, call_state, intent_service.policy)
        p3_boundary_rule = None if was_safety_check else detect_p3_boundary_rule(cleaned_text)
        return {
            "cleaned_text": cleaned_text,
            "pii_masked": pii_masked,
            "pii_notice": pii_notice,
            "slots_before": slots_before,
            "was_safety_check": was_safety_check,
            "safety_check_rule": safety_check_rule,
            "safety_followup_outcome": followup_outcome,
            "p3_boundary_rule": p3_boundary_rule,
            "t3_candidate": t3_rule is not None,
            "t3_candidate_rule": t3_rule,
            "p4_error": False,
            "p4_error_type": None,
            "blocked": False,
        }

    return guard_node
