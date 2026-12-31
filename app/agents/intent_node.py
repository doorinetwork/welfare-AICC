"""P4 발화 분석 노드 (`intent_node`).

- 2층 인텐트(정보 5 + 제어 5 + 기타 3), 감정, 문맥 위기(crisis_flag/crisis_rule), 구어체·STT 오타 보정 슬롯을 추출한다.
- 명확한 제어 인텐트(`ctrl.*`)는 패스트패스로 LLM 없이 즉시 판별한다.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.runtime import Runtime

from app.agents.state import CounselState, TurnContext
from app.rag.debug import record_payload
from app.rag.discovery import choice_name
from app.rag.queries import resolve_program
from app.schemas.intent import INFO_INTENTS, IntentAnalysisResult, WelfareSlots
from app.services.intent_service import P4_RECOVERABLE_ERRORS, IntentService, build_standalone_query
from app.services.pipeline_router import build_p4_error_fallback_analysis

logger = logging.getLogger("uvicorn.error")


def make_intent_node(intent_service: IntentService):
    async def intent_node(state: CounselState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        ctx = runtime.context
        cleaned_text = state["cleaned_text"]
        call_state = ctx.call_state
        effective_prev = ctx.prev_slots or (call_state.slots if call_state is not None else None)
        slots_before_resolution = effective_prev
        slot_states = call_state.slot_states if call_state is not None else None
        clarify_count = call_state.clarify_count if call_state is not None else 0
        t3_candidate = bool(state.get("t3_candidate"))
        t3_candidate_rule = state.get("t3_candidate_rule")
        p3_boundary_rule = state.get("p3_boundary_rule")
        choices = call_state.service_choices if call_state else None
        if choices and not t3_candidate and not p3_boundary_rule and call_state.last_missing_slots == ["service_name"]:
            if ctx.call_mode:
                reply = "".join(cleaned_text.split()).rstrip(".!?")
                if reply in {"다시요", "다시말해주세요", "다시말씀해주세요", "뭐라고요", "잘못들었어요"} or (
                    len(choices.names) > 1 and reply in {"예", "네", "맞아요"}
                ):
                    analysis = IntentAnalysisResult(
                        cleaned_text=cleaned_text, intent="ctrl.repeat", sentiment="neutral",
                        slots=call_state.slots, analysis_source="rule_fast",
                    )
                    return {"analysis": analysis, "context_resolution": "repeat_choices"}
            name = choice_name(cleaned_text, choices, call_mode=ctx.call_mode)
            if name:
                slots = call_state.slots.model_copy(update={"service_name": name})
                missing, question = intent_service._evaluate_pair_requirements(
                    choices.intent, slots, cleaned_text, slot_states, clarify_count,
                )
                analysis = IntentAnalysisResult(
                    cleaned_text=cleaned_text, intent=choices.intent, slots=slots,
                    sentiment="neutral", analysis_source="rule_fast",
                    needs_followup=bool(missing), missing_slots=missing, followup_question=question,
                    pair_id=f"{choices.intent}:{name}",
                    standalone_query=build_standalone_query(cleaned_text, choices.intent, slots),
                )
                return {"analysis": analysis, "context_resolution": "candidate_selection"}
        program, resolution = resolve_program(cleaned_text, effective_prev, ctx.history)
        if program and resolution == "history":
            effective_prev = (effective_prev or WelfareSlots()).model_copy(update={"service_name": program})
        record_payload(
            "context_rebuild", "completed",
            outcome=resolution, resolved_service_name=program,
            recent_messages=[{"role": role, "content": content} for role, content in ctx.history[-8:]],
            slots_before=slots_before_resolution.model_dump(mode="json", exclude_none=True) if slots_before_resolution else None,
            intent_input_slots=effective_prev.model_dump(mode="json", exclude_none=True) if effective_prev else None,
            slot_states=dict(slot_states or {}),
        )

        was_safety_check = bool(state.get("was_safety_check"))
        ctx_kwargs: dict[str, Any] = {}
        if not was_safety_check:
            prev_intent = call_state.last_intent if call_state is not None else None
            pending_q: str | None = None
            if call_state is not None:
                if call_state.pending_followup_question:
                    pending_q = call_state.pending_followup_question
                elif call_state.last_assistant_reply and "?" in call_state.last_assistant_reply:
                    pending_q = call_state.last_assistant_reply
            if pending_q is None and ctx.history:
                for role, content in reversed(ctx.history):
                    if role == "assistant":
                        if "?" in content:
                            pending_q = content
                        break
            prev_user: str | None = None
            if pending_q and ctx.history:
                for role, content in reversed(ctx.history):
                    if role == "user":
                        prev_user = content
                        break
            if prev_intent:
                ctx_kwargs["prev_intent"] = prev_intent
            if pending_q:
                ctx_kwargs["pending_followup_question"] = pending_q
            if prev_user:
                ctx_kwargs["prev_user_utterance"] = prev_user

        if t3_candidate or p3_boundary_rule:
            ctx_kwargs["skip_fast_path"] = True

        try:
            analysis = await intent_service.aanalyze(
                cleaned_text,
                prev_slots=effective_prev,
                slot_states=slot_states,
                clarify_count=clarify_count,
                **ctx_kwargs,
            )
        except P4_RECOVERABLE_ERRORS as exc:
            err_type = type(exc).__name__
            logger.warning(
                "p4_error_fallback request_id=%s t3_candidate=%s p3_boundary_rule=%s was_safety_check=%s error=%s",
                ctx.request_id, t3_candidate, p3_boundary_rule, was_safety_check, err_type,
            )
            record_payload(
                "p4_error_fallback",
                "triggered",
                t3_candidate=t3_candidate,
                t3_candidate_rule=t3_candidate_rule,
                p3_boundary_rule=p3_boundary_rule,
                was_safety_check=was_safety_check,
                error=err_type,
            )
            analysis = build_p4_error_fallback_analysis(
                cleaned_text,
                prev_slots=effective_prev,
                t3_candidate=t3_candidate,
                t3_candidate_rule=t3_candidate_rule,  # type: ignore[arg-type]
            )
            return {
                "analysis": analysis,
                "p4_error": True,
                "p4_error_type": err_type,
                "context_resolution": "p4_error",
            }
        if program and analysis.intent in INFO_INTENTS and analysis.crisis_flag == "none":
            analysis.slots = analysis.slots.model_copy(update={"service_name": program})
            analysis.pair_id = f"{analysis.intent}:{program}"
            analysis.topic_changed = False
            analysis.standalone_query = build_standalone_query(cleaned_text, analysis.intent, analysis.slots)
            if analysis.missing_slots == ["service_name"]:
                analysis.missing_slots = []
                analysis.needs_followup = False
                analysis.followup_question = None
        record_payload(
            "context_rebuild_result", "completed", intent=analysis.intent,
            resolved_slots=analysis.slots.model_dump(mode="json", exclude_none=True),
            standalone_query=analysis.standalone_query, needs_followup=analysis.needs_followup,
            missing_slots=analysis.missing_slots,
        )
        return {"analysis": analysis, "context_resolution": resolution}

    return intent_node
