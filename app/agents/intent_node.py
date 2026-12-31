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
from app.schemas.intent import (
    INFO_INTENTS,
    PROFILE_LIST_KEYS,
    PROFILE_SCALAR_KEYS,
    IntentAnalysisResult,
    WelfareSlots,
    extract_slots_rule,
)
from app.services.intent_service import DIRECT_REPEAT_RE, P4_RECOVERABLE_ERRORS, IntentService, build_standalone_query
from app.services.pipeline_router import UNKNOWN_REPLY_RE, build_p4_error_fallback_analysis

logger = logging.getLogger("uvicorn.error")


def _seed_profile_slots_from_history(
    history: tuple[tuple[str, str], ...] | list[tuple[str, str]] | None,
    base_slots: WelfareSlots | None,
    slot_states: dict[str, str] | None = None,
) -> tuple[WelfareSlots | None, dict[str, Any]]:
    """이전 사용자 발화 이력에서 누락된 결정적 프로필 슬롯(지역·나이·수급·가구 등)을 보완한다.

    이미 확보된 슬롯이나 `unknown` 확정 슬롯은 덮어쓰지 않는다.
    """
    if not history:
        return base_slots, {}
    user_turns = [content.strip() for role, content in history if role == "user" and content and content.strip()]
    if not user_turns:
        return base_slots, {}
    states = slot_states or {}
    accumulated: dict[str, Any] = WelfareSlots().model_dump()
    for utterance in user_turns:
        extracted = extract_slots_rule(utterance).model_dump()
        for key in PROFILE_SCALAR_KEYS:
            if extracted.get(key) is not None:
                accumulated[key] = extracted[key]
        for key in PROFILE_LIST_KEYS:
            for item in extracted.get(key, []):
                if item and item not in accumulated[key]:
                    accumulated[key].append(item)

    merged = (base_slots or WelfareSlots()).model_dump()
    seeded: dict[str, Any] = {}
    for key in PROFILE_SCALAR_KEYS:
        state_key = "region" if key in ("region_sido", "region_sigungu") else key
        if states.get(key) == "unknown" or states.get(state_key) == "unknown":
            continue
        if merged.get(key) is None and accumulated.get(key) is not None:
            merged[key] = accumulated[key]
            seeded[key] = accumulated[key]
    for key in PROFILE_LIST_KEYS:
        if states.get(key) == "unknown":
            continue
        if not merged.get(key) and accumulated.get(key):
            merged[key] = list(accumulated[key])
            seeded[key] = list(accumulated[key])
    if not seeded:
        return base_slots, {}
    return WelfareSlots.model_validate(merged), seeded


def make_intent_node(intent_service: IntentService):
    async def intent_node(state: CounselState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        ctx = runtime.context
        cleaned_text = state["cleaned_text"]
        call_state = ctx.call_state
        # 대화 이력이 전달되었으나 새 CallState로 초기화된 경우 턴 수와 연속 되묻기 횟수를 이력에서 복원
        if call_state is not None and ctx.history and call_state.turn_id <= 1:
            prior_user_turns = sum(1 for role, content in ctx.history if role == "user" and content and content.strip())
            if prior_user_turns > 0:
                call_state.turn_id = prior_user_turns + 1
            if call_state.clarify_count == 0:
                trailing_q = 0
                for role, content in reversed(ctx.history):
                    if role == "assistant":
                        if "?" in (content or ""):
                            trailing_q += 1
                        else:
                            break
                if trailing_q > 0:
                    call_state.clarify_count = trailing_q
        effective_prev = ctx.prev_slots or (call_state.slots if call_state is not None else None)
        slot_states = call_state.slot_states if call_state is not None else None
        effective_prev, seeded_profile = _seed_profile_slots_from_history(
            ctx.history, effective_prev, slot_states
        )
        if seeded_profile and call_state is not None:
            call_state.slots = effective_prev or call_state.slots
            for k in seeded_profile:
                call_state.slot_states.setdefault(k, "explicit")
                if k in ("region_sido", "region_sigungu"):
                    call_state.slot_states.setdefault("region", "explicit")
        slots_before_resolution = effective_prev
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
            if ctx.history:
                for role, content in reversed(ctx.history):
                    if role == "user" and content.strip():
                        prev_user = content.strip()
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
        if (
            not was_safety_check
            and analysis.crisis_flag == "none"
            and UNKNOWN_REPLY_RE.search(cleaned_text)
            and not DIRECT_REPEAT_RE.search(cleaned_text)
            and ctx_kwargs.get("prev_user_utterance")
            and (
                (analysis.needs_followup and not analysis.missing_slots)
                or analysis.intent in ("ctrl.repeat", "chitchat")
            )
        ):
            # 직전 되묻기에 '모름'으로 응답한 경우 추가 되묻기나 ctrl.repeat 오분류 대신 직전 주제로 선안내·검색 진행
            analysis.needs_followup = False
            analysis.followup_question = None
            if analysis.intent not in INFO_INTENTS:
                analysis.intent = "ask.eligibility"
            analysis.standalone_query = build_standalone_query(
                ctx_kwargs["prev_user_utterance"], analysis.intent, analysis.slots
            )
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
