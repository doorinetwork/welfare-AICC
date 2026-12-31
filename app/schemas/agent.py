from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.schemas.call_state import EscalationRule, EscalationTier, ExitCode, RouteType
from app.schemas.conversations import ConversationTopic


Status = Literal['completed','insufficient_evidence','incomplete']


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Validation(Contract):
    citations_match_context: bool
    required_tools_observed: bool


class HandoffStatus(Contract):
    """통화자·게이트웨이용 최소 이관 메타데이터 (handoff_summary 등 내부 요약은 절대 포함하지 않음)."""

    route: RouteType | None = None
    exit_code: ExitCode | None = None
    escalate_to_human: bool = False
    escalation_tier: EscalationTier | None = None
    escalation_rule: EscalationRule | None = None
    crisis_suspect_flag: bool = False
    p4_error: bool = False


class AskResponse(Contract):
    request_id: str
    status: Status
    answer: str
    validation: Validation
    latency_ms: float
    # answer 앞부분으로 먼저 전송된 선응답(공감·양해·사과·인사). 클라이언트는 이미 재생한 부분을 건너뛴다.
    ack: str | None = None
    conversation_topic: ConversationTopic | None = None
    handoff: HandoffStatus | None = None
