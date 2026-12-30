"""P5 분기 결정 노드 (`router_node`).

- v2.3 4단 우선순위(문맥 위기 → 제어/분노 → Tier 2 업무 경계 → P5 되묻기/정상 답변)로 `RouteDecision`을 확정한다.
- 즉시 응답 분기(`should_call_agent=False`)는 에이전트·RAG를 거치지 않고 바로 응답 이벤트를 송출한다.
"""

from __future__ import annotations

from typing import Any

from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime

from app.agents.state import CounselState, TurnContext
from app.agents.rag_node import NO_EVIDENCE_ANSWER
from app.rag.debug import record, search_trace
from app.rag.discovery import call_question, find_services
from app.schemas.call_state import ServiceChoices
from app.services.intent_service import IntentService, build_standalone_query
from app.services.pipeline_router import _commit_turn_state, decide_route


def make_router_node(intent_service: IntentService, *, rag_service: Any = None, debug: bool = False):
    async def router_node(state: CounselState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        ctx = runtime.context
        writer = get_stream_writer()
        analysis = state["analysis"]
        assert analysis is not None

        assert ctx.call_state is not None
        decision = decide_route(
            analysis,
            policy=intent_service.policy,
            call_state=ctx.call_state,
            t3_candidate=bool(state.get("t3_candidate")),
            t3_candidate_rule=state.get("t3_candidate_rule"),  # type: ignore[arg-type]
            p4_error=bool(state.get("p4_error")),
            p4_error_type=state.get("p4_error_type"),
            was_safety_check=bool(state.get("was_safety_check")),
            safety_check_rule=state.get("safety_check_rule"),  # type: ignore[arg-type]
            safety_followup_outcome=state.get("safety_followup_outcome"),
            p3_boundary_rule=state.get("p3_boundary_rule"),  # type: ignore[arg-type]
        )
        resolution = state.get("context_resolution")
        if resolution in ("ambiguous", "unresolved") and decision.action.startswith("proceed_rag_"):
            max_clarify = int(intent_service.policy.get("routing_policy", {}).get("max_clarify_turns", 2))
            decision.should_call_agent = False
            if ctx.call_state.clarify_count >= max_clarify or ctx.call_state.slot_states.get("service_name") == "unknown":
                decision.action = "direct_reply"
                decision.route = "unknown"
                decision.exit_code = "E2"
                decision.direct_response = NO_EVIDENCE_ANSWER
            else:
                question = "어떤 복지 제도를 말씀하시는지 제도 이름을 알려주시겠어요?"
                decision.action = "ask_followup"
                decision.route = "clarify"
                decision.exit_code = None
                decision.direct_response = question
                analysis.needs_followup = True
                analysis.missing_slots = ["service_name"]
                analysis.followup_question = question
            # A model guess is not an established topic when the reference is ambiguous.
            analysis.slots = analysis.slots.model_copy(update={"service_name": None})
            analysis.pair_id = analysis.intent
            analysis.standalone_query = None
            with search_trace(ctx.request_id, enabled=debug):
                record("context_resolution", "completed", outcome=resolution, action=decision.action)
                record("query_rewrite", "skipped", reason="unresolved_context")
                record("query_expansion", "skipped", reason="unresolved_context")
                record("retrieval", "skipped", reason="unresolved_context")
        candidates = ()
        inferred_service = False
        previous = ctx.call_state.service_choices
        if (ctx.call_mode and previous and analysis.intent == "ctrl.repeat"
                and decision.should_call_agent and decision.action == "direct_reply"):
            candidates = tuple(previous.names)
            decision.should_call_agent = False
            decision.route = "clarify"
            decision.exit_code = None
            decision.direct_response = call_question(candidates)
        elif (decision.action == "ask_followup" and resolution not in ("ambiguous", "unresolved")
                and ctx.call_state.slot_states.get("service_name") != "unknown"):
            with search_trace(ctx.request_id, enabled=debug):
                candidates, focus = await find_services(rag_service, analysis)
            if len(candidates) == 1 and focus.confident(candidates[0]):
                # Resolve the search target without assuming eligibility.
                name = candidates[0]
                analysis.slots = analysis.slots.model_copy(update={"service_name": name})
                analysis.pair_id = f"{analysis.intent}:{name}"
                analysis.standalone_query = build_standalone_query(
                    analysis.cleaned_text, analysis.intent, analysis.slots,
                )
                analysis.missing_slots, question = intent_service._evaluate_pair_requirements(
                    analysis.intent, analysis.slots, analysis.cleaned_text,
                    ctx.call_state.slot_states, ctx.call_state.clarify_count,
                )
                analysis.needs_followup = bool(analysis.missing_slots)
                analysis.followup_question = decision.direct_response = question
                if not analysis.needs_followup:
                    decision.action = intent_service.policy["intents"][analysis.intent]["default_action"]
                    decision.route = "answer"
                    decision.exit_code = "E1"
                    decision.should_call_agent = True
                inferred_service = True
            elif candidates:
                if ctx.call_mode:
                    question = call_question(candidates)
                elif len(candidates) == 1:
                    question = f"찾으시는 제도가 ‘{candidates[0]}’인가요?"
                else:
                    options = ", ".join(f"{i}번 {name}" for i, name in enumerate(candidates, 1))
                    question = f"관련 제도를 찾았어요. {options}. 어느 제도인지 번호나 이름으로 알려주시겠어요?"
                decision.direct_response = analysis.followup_question = question
            elif focus.strict and focus.groups and not focus.ambiguous:
                topic = " ".join(group[0] for group in focus.groups)
                decision.direct_response = analysis.followup_question = (
                    f"{topic} 관련 제도를 확인하려면 조금 더 구체적인 이름을 알려주시겠어요?"
                )

        _commit_turn_state(
            ctx.call_state,
            decision,
            slots_before=state.get("slots_before") or {},
            pii_masked=bool(state.get("pii_masked")),
            pii_notice=state.get("pii_notice"),
            request_id=ctx.request_id,
            candidate_services=candidates,
            inferred_service=inferred_service or resolution == 'history',
            p4_error=bool(state.get("p4_error")),
            p4_error_type=state.get("p4_error_type"),
        )
        ctx.call_state.service_choices = ServiceChoices(
            turn_id=ctx.call_state.turn_id,
            intent=previous.intent if previous and analysis.intent == "ctrl.repeat" else analysis.intent,
            names=list(candidates),
        ) if candidates and not inferred_service else None


        if not decision.should_call_agent and decision.direct_response:
            reply = decision.direct_response
            writer({"type": "delta", "text": reply})
            writer({
                "type": "final",
                "answer": reply,
                "route": decision.route,
                "exit_code": decision.exit_code,
                "decision": decision,
            })
            return {"decision": decision, "final_answer": reply}

        return {"decision": decision}

    return router_node
