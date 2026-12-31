"""LangGraph 멀티 노드 워크플로우(`app/agents/`)를 실행해 SSE 응답을 생성하는 채팅 에이전트 서비스.

- `MessageService`가 전달하는 `history`·`call_state` 계약을 그대로 유지한다.
- 노드별 책임(guard → intent → router → [rag] → answer → output)은 `app/agents/` 아래 파일별로 분리 관리한다.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing, nullcontext
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from app.agents import CounselGraph, TurnContext, initial_state
from app.core.models import make_model
from app.guardrails import GuardrailError
from app.rag.debug import SearchTrace
from app.schemas.agent import AskResponse, HandoffStatus, Validation
from app.schemas.call_state import CallState
from app.schemas.conversations import ConversationTopic
from app.schemas.intent import RouteDecision, WelfareSlots
from app.services.ack_agent import AckAgent
from app.services.chat import sse_event
from app.services.errors import ServiceError, llm_error, safe_diagnostic
from app.services.intent_service import IntentService
from app.services.metrics import Meter

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

    from app.core.settings import Settings

logger = logging.getLogger("uvicorn.error")


class AgentService:
    def __init__(
        self,
        settings: Settings,
        repo,
        rag_service,
        model_factory: Callable[[], ChatOllama] | None = None,
        *,
        intent_service: IntentService | None = None,
        ack_agent: AckAgent | None = None,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.rag_service = rag_service
        self.model_factory = model_factory or (lambda: make_model(self.settings))
        self.intent_service = intent_service or IntentService(self.settings)
        self.ack_agent = ack_agent or AckAgent(self.settings)
        self.counsel_graph = CounselGraph(
            self.settings,
            intent_service=self.intent_service,
            rag_service=self.rag_service,
            model_factory=self.model_factory,
            ack_agent=self.ack_agent,
        )
        self._compiled_graph = self.counsel_graph.compile()

    @staticmethod
    def _handoff_status_from_decision(decision: RouteDecision | None) -> HandoffStatus | None:
        if decision is None:
            return None
        trace = decision.turn_trace or {}
        return HandoffStatus(
            route=decision.route,
            exit_code=decision.exit_code,
            escalate_to_human=bool(decision.escalate_to_human),
            escalation_tier=decision.escalation_tier,
            escalation_rule=decision.escalation_rule,
            crisis_suspect_flag=bool(decision.crisis_suspect_flag),
            p4_error=bool(trace.get("p4_error", False)),
        )

    # 최종 응답을 AskResponse 계약에 맞춰 SSE done 이벤트로 직렬화 (handoff_summary는 절대 포함하지 않음)
    def _done_event(
        self, request_id: str, answer: str, meter: Meter, ack: str | None = None,
        conversation_topic: ConversationTopic | None = None,
        handoff: HandoffStatus | None = None,
    ) -> str:
        response = AskResponse(
            request_id=request_id,
            status="completed" if answer.strip() else "incomplete",
            answer=answer,
            validation=Validation(citations_match_context=True, required_tools_observed=True),
            latency_ms=meter.summary()["latency_ms"],
            ack=ack,
            conversation_topic=conversation_topic,
            handoff=handoff,
        )
        exclude: set[str] = set()
        if conversation_topic is None:
            exclude.add("conversation_topic")
        if handoff is None:
            exclude.add("handoff")
        return sse_event(
            "done", response.model_dump(mode="json", exclude=exclude or None),
        )

    # LangGraph 멀티 노드 실행 결과를 SSE 이벤트(delta / done / error)로 스트리밍 반환
    async def ask(
        self,
        question: str,
        *,
        request_id: str | None = None,
        meter: Meter | None = None,
        history: Sequence[tuple[str, str]] = (),
        prev_slots: WelfareSlots | None = None,
        call_state: CallState | None = None,
        call_mode: bool = False,
        on_decision: Callable[[RouteDecision], None] | None = None,
    ) -> AsyncGenerator[str, None]:
        request_id = request_id or str(uuid4())
        meter = meter or Meter(self.settings)
        ctx = TurnContext(
            question=question,
            request_id=request_id,
            meter=meter,
            history=history,
            prev_slots=prev_slots,
            call_state=call_state,
            call_mode=call_mode,
        )

        final_event: dict[str, Any] | None = None
        ack_text: str | None = None
        trace = (
            SearchTrace(request_id, include_payloads=True)
            if self.settings.rag_search_debug and self.settings.rag_search_debug_payloads
            else None
        )
        try:
            stream = self._compiled_graph.astream(
                initial_state(),
                context=ctx,
                stream_mode="custom",
            )
            async with aclosing(stream) as events:
                while True:
                    with trace.capture() if trace else nullcontext():
                        event = await anext(events, None)
                    if event is None:
                        break
                    if event["type"] == "ack":
                        ack_text = event["text"]
                        yield sse_event("ack", {"text": event["text"], "kind": event["kind"]})
                    elif event["type"] == "delta":
                        yield sse_event("delta", {"text": event["text"]})
                    elif event["type"] == "final":
                        final_event = event
        except GuardrailError as exc:
            message = str(exc)
            yield sse_event("delta", {"text": message})
            yield self._done_event(request_id, message, meter, ack_text)
            return
        except Exception as exc:
            error = llm_error(exc)
            logger.warning("채팅 스트림 오류 diagnostic=%s", safe_diagnostic(error))
            yield sse_event("error", error.envelope())
            return
        finally:
            if trace:
                trace.finish()

        if final_event is None:
            yield sse_event("error", ServiceError("INTERNAL_ERROR", "internal_error").envelope())
            return

        decision = final_event.get("decision")
        if decision is not None and on_decision is not None:
            on_decision(decision)

        yield self._done_event(
            request_id,
            final_event.get("answer", ""),
            meter,
            final_event.get("ack", ack_text),
            final_event.get("conversation_topic"),
            self._handoff_status_from_decision(decision),
        )
