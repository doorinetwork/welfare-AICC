"""정적 상담 화면의 채팅 계약을 대화·메시지 서비스에 연결한다."""
import asyncio
import json
from contextlib import aclosing
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from app.api.conversations import Conversations, CurrentToken, _not_found
from app.api.messages import Messages, _require_open, owned_conversation
from app.schemas.conversations import ConversationDetailItem
from app.schemas.messages import MessageRole, MessageStatus
from app.services.ack_agent import CALL_WAIT_TEXT

WAIT_DELAY = 0.9
router = APIRouter(tags=['static chat'])


class StaticPrompt(BaseModel):
    call_mode: bool = False
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def static_conversation(
    thread_id: Annotated[str, Header(alias='X-Thread-ID')],
    token: CurrentToken, conversations: Conversations,
) -> ConversationDetailItem:
    try:
        conversation_id = UUID(thread_id)
    except ValueError:
        raise _not_found() from None
    return owned_conversation(conversation_id, token, conversations)


Thread = Annotated[ConversationDetailItem, Depends(static_conversation)]


@router.get('/chat')
def chat_history(conversation: Thread, messages: Messages) -> list[dict[str, str]]:
    return [
        {'role': 'user' if item.role == MessageRole.USER else 'assistant', 'content': item.content}
        for item in messages.list(conversation.id)
        if item.status == MessageStatus.COMPLETED and item.content
        and item.role in (MessageRole.USER, MessageRole.ASSISTANT, MessageRole.AGENT)
    ]


@router.post('/chat', response_class=StreamingResponse)
async def chat(body: StaticPrompt, conversation: Thread, token: CurrentToken, messages: Messages):
    _require_open(conversation)
    events = await messages.stream(conversation.id, token, content=body.message, call_mode=body.call_mode)

    async def lines():
        async with aclosing(chat_parts(events, call_mode=body.call_mode)) as parts:
            async for part in parts:
                yield json.dumps(part, ensure_ascii=False) + '\n' if part else '\n'

    return StreamingResponse(lines(), media_type='application/x-ndjson',
                             headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})


async def chat_parts(events, *, call_mode=False):
    """Hold only the fixed call prompt while waiting for the first answer."""
    async with aclosing(_parts(events)) as parts:
        async for part in parts:
            if not (call_mode and part and part.get('pre_response')
                    and part['message']['content'].strip() == CALL_WAIT_TEXT):
                yield part
                continue
            # A timeout must not cancel the underlying generation stream.
            upcoming = asyncio.create_task(_next_answer(parts))
            try:
                ready, _ = await asyncio.wait({upcoming}, timeout=WAIT_DELAY)
                if not ready:
                    yield part
                following = await upcoming
                if following is not None:
                    yield following
            finally:
                if not upcoming.done():
                    upcoming.cancel()
                    await asyncio.gather(upcoming, return_exceptions=True)


async def _next_answer(parts):
    async for part in parts:
        if not part:
            continue
        if 'message' not in part or part['message']['content'].strip():
            return part
    return None


async def _parts(events):
    async with aclosing(events):
        async for event in events:
            name, _, data = event.partition('\ndata: ')
            if not data:
                yield None
                continue
            payload = json.loads(data)
            if name in ('event: ack', 'event: delta'):
                part = {'message': {'content': payload['text']}, 'pre_response': name == 'event: ack'}
            elif name == 'event: done' and payload['assistant_message']['status'] == MessageStatus.COMPLETED:
                part = {'done': True, 'answer': payload['assistant_message']['content']}
                if payload.get('handoff') is not None:
                    part['handoff'] = payload['handoff']
            elif name == 'event: started':
                part = {'message_id': payload['assistant_message']['id']}
            else:
                part = {'error': '답변을 받지 못했습니다. 다시 시도해 주세요.'}
            yield part
