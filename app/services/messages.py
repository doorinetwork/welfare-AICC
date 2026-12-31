from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from app.schemas.agent import AskResponse, HandoffStatus
from app.schemas.call_state import CallState
from app.schemas.handoff import HandoffRecord
from app.schemas.intent import RouteDecision, extract_slots_rule, merge_slots, starts_new_search_topic
from app.schemas.messages import MessageGenerationResponse, MessageResponse, MessageStatus
from app.services.chat import sse_event
from app.services.errors import ServiceError, llm_error, safe_diagnostic
from app.services.sessions import _hash_token

if TYPE_CHECKING:
    from app.agent import AgentService
    from app.repositories.messages import MessageRepository


logger = logging.getLogger('uvicorn.error')


@dataclass(frozen=True)
class _GeneratedTurn:
    message: MessageResponse
    handoff: HandoffStatus | None = None


class MessageService:
    _MAX_CALL_STATES = 500

    def __init__(self, repo: MessageRepository, agent: AgentService) -> None:
        self.repo = repo
        self.agent = agent
        self._tasks: dict[UUID, tuple[UUID, asyncio.Task[_GeneratedTurn]]] = {}
        # 대화 단위 누적 상태(CallState) Write-Through LRU 캐시 (원본은 DB 암호화 체크포인트 영속화)
        self._call_states: dict[UUID, CallState] = {}

    # 대화 ID별 CallState 조회·생성 (메모리 캐시 → DB 영속 상태 → DB history 프로필 슬롯 자동 복원)
    def _get_or_init_call_state(
        self,
        conversation_id: UUID,
        history: list[tuple[str, str]],
        *,
        persisted: CallState | None = None,
    ) -> CallState:
        state = self._call_states.get(conversation_id)
        if state is not None:
            # LRU 순서 갱신
            self._call_states[conversation_id] = self._call_states.pop(conversation_id)
            return state
        if len(self._call_states) >= self._MAX_CALL_STATES:
            self._call_states.pop(next(iter(self._call_states)))
        if persisted is not None:
            state = persisted
            state.call_id = str(conversation_id)
        else:
            state = CallState(call_id=str(conversation_id))
            seeded = None
            for role, text in history:
                if role == 'user' and text:
                    current = extract_slots_rule(text)
                    seeded = merge_slots(seeded, current, topic_changed=starts_new_search_topic(text, seeded, current))
            if seeded is not None:
                state.sync_slot_states(seeded, source='inferred')
        self._call_states[conversation_id] = state
        return state

    @staticmethod
    def _build_handoff_record(
        conversation_id: UUID,
        message_id: UUID,
        user_text: str,
        call_state: CallState,
        handoff: HandoffStatus | None,
        decision: RouteDecision | None,
    ) -> HandoffRecord | None:
        is_handoff = bool(
            (decision is not None and (
                decision.escalate_to_human
                or decision.route in ('handoff_t1', 'handoff_t2', 'handoff_t3')
                or bool(decision.handoff_summary)
            ))
            or (handoff is not None and handoff.escalate_to_human)
        )
        if not is_handoff:
            return None
        trace = (decision.turn_trace or {}) if decision is not None else {}
        route = (decision.route if decision is not None else None) or (handoff.route if handoff else None)
        exit_code = (decision.exit_code if decision is not None else None) or (handoff.exit_code if handoff else None)
        tier = (decision.escalation_tier if decision is not None else None) or (handoff.escalation_tier if handoff else None)
        rule = (decision.escalation_rule if decision is not None else None) or (handoff.escalation_rule if handoff else None)
        crisis_suspect = bool(
            (decision.crisis_suspect_flag if decision is not None else False)
            or (handoff.crisis_suspect_flag if handoff else False)
        )
        p4_error = bool(trace.get('p4_error', False) or (handoff.p4_error if handoff else False))
        secondary_rules = list(
            trace.get('secondary_crisis_rules')
            or (call_state.tier1_secondary_rules if tier == 'tier1' else [])
        )
        summary = (decision.handoff_summary if decision is not None else None) or ''
        if not summary:
            summary = call_state.build_handoff_summary(
                user_text,
                tier=tier or 'tier3',
                rule=rule or 'R9',
                intent=decision.analysis.intent if decision is not None else call_state.last_intent,
                crisis_suspect_flag=crisis_suspect,
            )
        return HandoffRecord(
            conversation_id=conversation_id,
            message_id=message_id,
            recorded_at=datetime.now(UTC),
            route=route,
            exit_code=exit_code,
            escalate_to_human=True,
            escalation_tier=tier,
            escalation_rule=rule,
            secondary_crisis_rules=secondary_rules,
            crisis_suspect_flag=crisis_suspect,
            p4_error=p4_error,
            handoff_summary=summary,
        )

    def list(self, conversation_id: UUID) -> list[MessageResponse]:
        return self.repo.list(conversation_id)

    def get(self, conversation_id: UUID, message_id: UUID) -> MessageResponse | None:
        return self.repo.get(conversation_id, message_id)

    def get_handoff(self, conversation_id: UUID) -> HandoffRecord | None:
        if self.repo is None or not hasattr(self.repo, 'load_handoff'):
            return None
        return self.repo.load_handoff(conversation_id)

    async def generate(
        self, conversation_id: UUID, token: str, *, content: str | None = None,
        regenerate_id: UUID | None = None, call_mode: bool = False,
    ) -> MessageGenerationResponse:
        user, assistant, task = await self._start(conversation_id, token, content, regenerate_id, call_mode=call_mode)
        return await self._result(conversation_id, user, assistant, task)

    async def stream(
        self, conversation_id: UUID, token: str, *, content: str | None = None,
        regenerate_id: UUID | None = None, call_mode: bool = False,
    ) -> AsyncIterator[str]:
        queue: asyncio.Queue[str] = asyncio.Queue()
        connected = True

        def emit(event: str) -> None:
            if connected:
                queue.put_nowait(event)

        user, assistant, task = await self._start(conversation_id, token, content, regenerate_id, emit, call_mode=call_mode)

        async def events() -> AsyncIterator[str]:
            nonlocal connected
            pending: asyncio.Task[str] | None = None
            try:
                started = MessageGenerationResponse(user_message=user, assistant_message=assistant)
                yield sse_event('started', started.model_dump(mode='json', exclude={'handoff'}))
                while not task.done() or not queue.empty() or pending is not None:
                    if pending is None:
                        pending = asyncio.create_task(queue.get())
                    ready, _ = await asyncio.wait((pending, task), timeout=15, return_when=asyncio.FIRST_COMPLETED)
                    if pending in ready:
                        event = pending.result()
                        pending = None
                        yield event
                    elif task in ready:
                        if queue.empty():
                            break
                    else:
                        yield ': keep-alive\n\n'
                result = await self._result(conversation_id, user, assistant, task)
                name = 'cancelled' if result.assistant_message.status == MessageStatus.CANCELLED else 'done'
                exclude = {'handoff'} if result.handoff is None else None
                yield sse_event(name, result.model_dump(mode='json', exclude=exclude))
            except ServiceError as exc:
                yield sse_event('error', exc.envelope())
            except Exception as exc:
                logger.warning('메시지 스트림 오류 diagnostic=%s', safe_diagnostic(exc))
                yield sse_event('error', ServiceError('INTERNAL_ERROR').envelope())
            finally:
                connected = False
                if pending is not None:
                    pending.cancel()
                while not queue.empty():
                    queue.get_nowait()

        return events()

    async def _start(
        self, conversation_id: UUID, token: str, content: str | None,
        regenerate_id: UUID | None, emit: Callable[[str], None] | None = None,
        *, call_mode: bool = False,
    ) -> tuple[MessageResponse, MessageResponse, asyncio.Task[_GeneratedTurn]]:
        user, assistant = await run_in_threadpool(
            self.repo.start, conversation_id, _hash_token(token), content, regenerate_id,
        )
        task = asyncio.create_task(self._generate(
            conversation_id, user, assistant, emit, update_topic=regenerate_id is None, call_mode=call_mode,
        ))
        self._tasks[assistant.id] = (conversation_id, task)
        task.add_done_callback(lambda finished: self._forget(assistant.id, finished))
        return user, assistant, task

    async def _result(
        self, conversation_id: UUID, user: MessageResponse,
        assistant: MessageResponse, task: asyncio.Task[_GeneratedTurn],
    ) -> MessageGenerationResponse:
        try:
            turn = await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
            turn = _GeneratedTurn(message=await self._get_required(conversation_id, assistant.id))
        return MessageGenerationResponse(
            user_message=user, assistant_message=turn.message, handoff=turn.handoff,
        )

    def _forget(self, message_id: UUID, task: asyncio.Task[_GeneratedTurn]) -> None:
        self._tasks.pop(message_id, None)
        if not task.cancelled():
            task.exception()

    async def _get_required(self, conversation_id: UUID, message_id: UUID) -> MessageResponse:
        message = await run_in_threadpool(self.repo.get, conversation_id, message_id)
        if message is None:
            raise ServiceError('MESSAGE_NOT_FOUND')
        return message

    async def _generate(
        self, conversation_id: UUID, user: MessageResponse, assistant: MessageResponse,
        emit: Callable[[str], None] | None,
        *, update_topic: bool = True, call_mode: bool = False,
    ) -> _GeneratedTurn:
        started = await run_in_threadpool(
            self.repo.transition, conversation_id, assistant.id, MessageStatus.PROCESSING,
        )
        if started is None:
            return _GeneratedTurn(message=await self._get_required(conversation_id, assistant.id))

        try:
            history = await run_in_threadpool(self.repo.history, conversation_id, user.sequence_no)
            persisted: CallState | None = None
            if (
                conversation_id not in self._call_states
                and self.repo is not None
                and hasattr(self.repo, 'load_call_state')
            ):
                persisted = await run_in_threadpool(self.repo.load_call_state, conversation_id)
            call_state = self._get_or_init_call_state(conversation_id, history, persisted=persisted)
            response, decision = await self._answer(
                user, assistant, history, call_state, emit, call_mode=call_mode,
            )
            handoff_record = self._build_handoff_record(
                conversation_id, assistant.id, user.content or '', call_state, response.handoff, decision,
            )
            completed = await run_in_threadpool(
                self.repo.transition,
                conversation_id,
                assistant.id,
                MessageStatus.COMPLETED,
                response.answer,
                conversation_topic=response.conversation_topic if update_topic else None,
                call_state=call_state,
                handoff_record=handoff_record,
            )
        except Exception as exc:
            # 실패 턴의 미확정 메모리 상태가 다음 턴으로 번지지 않도록 캐시를 비워 DB 기준선에서 재복원한다.
            self._call_states.pop(conversation_id, None)
            failed = await run_in_threadpool(
                self.repo.transition, conversation_id, assistant.id, MessageStatus.FAILED,
            )
            if failed is None:
                return _GeneratedTurn(message=await self._get_required(conversation_id, assistant.id))
            raise llm_error(exc) from exc
        message = completed or await self._get_required(conversation_id, assistant.id)
        return _GeneratedTurn(message=message, handoff=response.handoff)

    async def _answer(
        self, user: MessageResponse, assistant: MessageResponse, history: list[tuple[str, str]],
        call_state: CallState, emit: Callable[[str], None] | None,
        *, call_mode: bool = False,
    ) -> tuple[AskResponse, RouteDecision | None]:
        decisions: list[RouteDecision] = []
        async with aclosing(self.agent.ask(
            user.content or '',
            request_id=str(assistant.id),
            history=history,
            call_state=call_state,
            call_mode=call_mode,
            on_decision=decisions.append,
        )) as events:
            async for event in events:
                name, _, payload = event.partition('\ndata: ')
                if name in ('event: ack', 'event: delta') and emit is not None:
                    emit(event)
                if name == 'event: done':
                    response = AskResponse.model_validate_json(payload)
                    if response.status == 'completed':
                        return response, (decisions[-1] if decisions else None)
                    break
                if name == 'event: error':
                    break
        raise ServiceError('LLM_UNAVAILABLE', 'generation_failed')

    async def cancel(self, conversation_id: UUID, message_id: UUID) -> None:
        updated = await run_in_threadpool(
            self.repo.transition, conversation_id, message_id, MessageStatus.CANCELLED,
        )
        if updated is None:
            message = await self._get_required(conversation_id, message_id)
            if message.status == MessageStatus.CANCELLED:
                return
            raise ServiceError('MESSAGE_CONFLICT', 'message_not_generating')
        if running := self._tasks.get(message_id):
            running[1].cancel()

    async def shutdown(self) -> None:
        running = list(self._tasks.items())
        await asyncio.gather(
            *(self.cancel(conversation_id, message_id) for message_id, (conversation_id, _) in running),
            return_exceptions=True,
        )
        for _, (_, task) in running:
            task.cancel()
        await asyncio.gather(*(task for _, (_, task) in running), return_exceptions=True)
