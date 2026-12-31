from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, StringConstraints

from app.schemas.agent import HandoffStatus


class MessageRole(StrEnum):
    USER = 'USER'
    ASSISTANT = 'ASSISTANT'
    SYSTEM = 'SYSTEM'
    TOOL = 'TOOL'
    AGENT = 'AGENT'


class MessageStatus(StrEnum):
    PENDING = 'PENDING'
    PROCESSING = 'PROCESSING'
    COMPLETED = 'COMPLETED'
    FAILED = 'FAILED'
    CANCELLED = 'CANCELLED'


class MessageCreate(BaseModel):
    call_mode: bool = False
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class MessageResponse(BaseModel):
    id: UUID
    role: MessageRole
    content: str | None
    sequence_no: int
    status: MessageStatus


class MessageListResponse(BaseModel):
    items: list[MessageResponse]


class MessageGenerationResponse(BaseModel):
    user_message: MessageResponse
    assistant_message: MessageResponse
    handoff: HandoffStatus | None = None
