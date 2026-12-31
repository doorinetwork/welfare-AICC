"""상담원·운영자 전용 이관 요약 조회 API (통화자 세션 인증과 엄격히 분리)."""

from __future__ import annotations

import hmac
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status

from app.api.messages import Messages
from app.schemas.handoff import HandoffRecord

router = APIRouter(prefix='/api/v1/operator', tags=['operator'])


def _extract_operator_key(
    x_operator_key: str | None,
    authorization: str | None,
) -> str | None:
    if x_operator_key:
        return x_operator_key.strip()
    if authorization:
        scheme, _, token = authorization.partition(' ')
        if scheme.lower() == 'bearer' and token.strip():
            return token.strip()
    return None


def require_operator(
    request: Request,
    response: Response,
    x_operator_key: Annotated[str | None, Header(alias='X-Operator-Key')] = None,
    authorization: Annotated[str | None, Header(alias='Authorization')] = None,
) -> None:
    response.headers['Cache-Control'] = 'no-store'
    runtime = request.app.state.get_runtime()
    configured = (getattr(runtime.settings, 'operator_api_key', '') or '').strip()
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail='운영자 인증 키가 설정되지 않았습니다.',
            headers={'Cache-Control': 'no-store'},
        )
    provided = _extract_operator_key(x_operator_key, authorization)
    if not provided or not hmac.compare_digest(provided.encode('utf-8'), configured.encode('utf-8')):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='유효한 운영자 인증 정보가 아닙니다.',
            headers={'Cache-Control': 'no-store'},
        )


@router.get(
    '/conversations/{conversation_id}/handoff',
    response_model=HandoffRecord,
    dependencies=[Depends(require_operator)],
)
def get_conversation_handoff(
    conversation_id: UUID,
    messages: Messages,
    response: Response,
) -> HandoffRecord:
    response.headers['Cache-Control'] = 'no-store'
    record = messages.get_handoff(conversation_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail='상담원 이관 기록을 찾을 수 없습니다.',
            headers={'Cache-Control': 'no-store'},
        )
    return record
