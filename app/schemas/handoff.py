"""운영자·상담원 전용 이관 요약 스키마 (통화자 응답 경로와 엄격히 분리)."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.call_state import (
    CrisisRule,
    EscalationRule,
    EscalationTier,
    ExitCode,
    RouteType,
)


class HandoffRecord(BaseModel):
    """상담원 화면 전달용 이관 레코드 (통화자용 AskResponse·/chat·/call/stream에 노출 금지)."""

    model_config = ConfigDict(extra='forbid')

    conversation_id: UUID
    message_id: UUID
    recorded_at: datetime
    route: RouteType | None = None
    exit_code: ExitCode | None = None
    escalate_to_human: bool = True
    escalation_tier: EscalationTier | None = None
    escalation_rule: EscalationRule | None = None
    secondary_crisis_rules: list[CrisisRule] = Field(default_factory=list)
    crisis_suspect_flag: bool = False
    p4_error: bool = False
    handoff_summary: str
