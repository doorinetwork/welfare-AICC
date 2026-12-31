from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import Connection, RowMapping, case, func, insert, select, update

from app.db.message_checkpoints import MessageCheckpoints
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.session import ClientSession
from app.schemas.call_state import CallState
from app.schemas.conversations import ConversationStatus, ConversationTopic
from app.schemas.handoff import HandoffRecord
from app.schemas.messages import MessageResponse, MessageRole, MessageStatus
from app.services.errors import ServiceError

if TYPE_CHECKING:
    from app.db.connection import Database


logger = logging.getLogger('uvicorn.error')
_MESSAGE_FIELDS = (Message.id, Message.role, Message.sequence_no, Message.status)
_IN_PROGRESS = (MessageStatus.PENDING, MessageStatus.PROCESSING)


class MessageRepository:
    def __init__(self, db: Database, checkpoint_key: str) -> None:
        self.db = db
        self.checkpoints = MessageCheckpoints(checkpoint_key)

    def list(self, conversation_id: UUID) -> list[MessageResponse]:
        query = (
            select(*_MESSAGE_FIELDS)
            .where(Message.conversation_id == conversation_id, Message.deleted_at.is_(None))
            .order_by(Message.sequence_no)
        )
        with self.db.read() as conn:
            rows = conn.execute(query).mappings().all()
            return [self._response(conn, conversation_id, row) for row in rows]

    def get(self, conversation_id: UUID, message_id: UUID) -> MessageResponse | None:
        query = select(*_MESSAGE_FIELDS).where(
            Message.conversation_id == conversation_id, Message.id == message_id,
            Message.deleted_at.is_(None),
        )
        with self.db.read() as conn:
            row = conn.execute(query).mappings().one_or_none()
            return self._response(conn, conversation_id, row) if row is not None else None

    def start(
        self, conversation_id: UUID, token_hash: str, content: str | None,
        regenerate_id: UUID | None,
    ) -> tuple[MessageResponse, MessageResponse]:
        conversation_query = (
            select(Conversation.status, Conversation.ended_at)
            .join(ClientSession, ClientSession.id == Conversation.client_session_id)
            .where(
                Conversation.id == conversation_id, Conversation.deleted_at.is_(None),
                ClientSession.token_hash == token_hash, ClientSession.expires_at > func.now(),
                ClientSession.revoked_at.is_(None),
            )
            .with_for_update(of=Conversation)
        )
        pending = select(Message.id).where(
            Message.conversation_id == conversation_id, Message.status.in_(_IN_PROGRESS),
            Message.deleted_at.is_(None),
        ).exists()
        sequence_query = select(func.coalesce(func.max(Message.sequence_no), 0)).where(
            Message.conversation_id == conversation_id,
        )

        with self.db.write() as conn:
            conversation = conn.execute(conversation_query).one_or_none()
            if conversation is None:
                raise ServiceError('CONVERSATION_NOT_FOUND')
            if conversation.status != ConversationStatus.ACTIVE or conversation.ended_at is not None:
                raise ServiceError('MESSAGE_CONFLICT', 'conversation_inactive')
            if conn.execute(select(pending)).scalar_one():
                raise ServiceError('MESSAGE_CONFLICT', 'generation_in_progress')

            sequence = conn.execute(sequence_query).scalar_one()
            if regenerate_id is None:
                sequence += 1
                user = self._insert(
                    conn, conversation_id, None, MessageRole.USER, content,
                    sequence, MessageStatus.COMPLETED,
                )
            else:
                user = self._get_prompt(conn, conversation_id, regenerate_id)

            assistant = self._insert(
                conn, conversation_id, user.id, MessageRole.ASSISTANT, None,
                sequence + 1, MessageStatus.PENDING,
            )
            self._touch_conversation(conn, conversation_id)
            return user, assistant

    def _get_prompt(self, conn: Connection, conversation_id: UUID, message_id: UUID) -> MessageResponse:
        assistant = Message.__table__.alias('assistant')
        query = (
            select(*_MESSAGE_FIELDS)
            .join(assistant, assistant.c.parent_message_id == Message.id)
            .where(
                assistant.c.id == message_id, assistant.c.conversation_id == conversation_id,
                assistant.c.role == MessageRole.ASSISTANT, assistant.c.deleted_at.is_(None),
                Message.conversation_id == conversation_id, Message.role == MessageRole.USER,
                Message.deleted_at.is_(None),
            )
        )
        row = conn.execute(query).mappings().one_or_none()
        if row is None:
            raise ServiceError('MESSAGE_NOT_FOUND')
        return self._response(conn, conversation_id, row)

    def _response(self, conn: Connection, conversation_id: UUID, row: RowMapping) -> MessageResponse:
        content = self.checkpoints.load(self.checkpoints.bind(conn), conversation_id, row.id)
        return MessageResponse.model_validate(dict(row, content=content))

    def _insert(
        self, conn: Connection, conversation_id: UUID, parent_id: UUID | None, role: MessageRole,
        content: str | None, sequence_no: int, status: MessageStatus,
    ) -> MessageResponse:
        query = (
            insert(Message)
            .values(
                conversation_id=conversation_id, parent_message_id=parent_id, role=role,
                sequence_no=sequence_no, status=status,
            )
            .returning(*_MESSAGE_FIELDS)
        )
        row = conn.execute(query).mappings().one()
        if content is not None:
            self.checkpoints.save(self.checkpoints.bind(conn), conversation_id, row.id, content)
        return MessageResponse.model_validate(dict(row, content=content))

    @staticmethod
    def _touch_conversation(
        conn: Connection, conversation_id: UUID, *, topic: ConversationTopic | None = None,
    ) -> None:
        query = update(Conversation).where(Conversation.id == conversation_id).values(updated_at=func.now())
        if topic is not None:
            legacy_auto_title = (
                (Conversation.title == "복지제도 추천")
                & Conversation.summary.startswith("복지제도 추천. 검색 근거:")
            )
            query = query.where(Conversation.deleted_at.is_(None)).values(
                title=case(
                    (func.nullif(func.btrim(Conversation.title), "").is_(None) | legacy_auto_title, topic.title),
                    else_=Conversation.title,
                ),
                summary=topic.summary,
            )
        conn.execute(query)

    def history(self, conversation_id: UUID, before: int) -> list[tuple[str, str]]:
        assistant = Message.__table__.alias('assistant')
        latest_answer = (
            select(assistant.c.id)
            .where(
                assistant.c.conversation_id == Message.conversation_id,
                assistant.c.parent_message_id == Message.id,
                assistant.c.role == MessageRole.ASSISTANT,
                assistant.c.status == MessageStatus.COMPLETED, assistant.c.deleted_at.is_(None),
            )
            .order_by(assistant.c.sequence_no.desc())
            .limit(1)
            .scalar_subquery()
        )
        query = (
            select(Message.id, latest_answer)
            .where(
                Message.conversation_id == conversation_id, Message.sequence_no < before,
                Message.role == MessageRole.USER, Message.status == MessageStatus.COMPLETED,
                Message.deleted_at.is_(None),
            )
            .order_by(Message.sequence_no)
        )
        with self.db.read() as conn:
            pairs = conn.execute(query).all()
            saver = self.checkpoints.bind(conn)
            history = []
            for user_id, answer_id in pairs:
                if answer_id is None:
                    continue
                user = self.checkpoints.load(saver, conversation_id, user_id)
                answer = self.checkpoints.load(saver, conversation_id, answer_id)
                if user and answer:
                    history.extend((('user', user), ('assistant', answer)))
            return history

    def load_call_state(self, conversation_id: UUID) -> CallState | None:
        with self.db.read() as conn:
            payload = self.checkpoints.load_call_state(self.checkpoints.bind(conn), conversation_id)
        if payload is None:
            return None
        try:
            return CallState.from_metadata(payload)
        except ValidationError:
            logger.warning('저장된 CallState 복원 실패 → 이력 기반 재초기화 conversation_id=%s', conversation_id)
            return None

    def save_call_state(self, conversation_id: UUID, call_state: CallState) -> None:
        with self.db.write() as conn:
            self.checkpoints.save_call_state(
                self.checkpoints.bind(conn), conversation_id, call_state.to_metadata(),
            )

    def load_handoff(self, conversation_id: UUID) -> HandoffRecord | None:
        exists_query = select(Conversation.id).where(
            Conversation.id == conversation_id,
            Conversation.deleted_at.is_(None),
        )
        with self.db.read() as conn:
            if conn.execute(exists_query).scalar_one_or_none() is None:
                return None
            payload = self.checkpoints.load_handoff(self.checkpoints.bind(conn), conversation_id)
        if payload is None:
            return None
        try:
            return HandoffRecord.model_validate(payload)
        except ValidationError:
            logger.warning('저장된 HandoffRecord 복원 실패 conversation_id=%s', conversation_id)
            return None

    def save_handoff(self, conversation_id: UUID, record: HandoffRecord) -> None:
        with self.db.write() as conn:
            self.checkpoints.save_handoff(
                self.checkpoints.bind(conn), conversation_id, record.model_dump(mode='json'),
            )

    def transition(
        self, conversation_id: UUID, message_id: UUID, status: MessageStatus, content: str | None = None,
        *, conversation_topic: ConversationTopic | None = None,
        call_state: CallState | None = None,
        handoff_record: HandoffRecord | None = None,
    ) -> MessageResponse | None:
        allowed = {
            MessageStatus.PROCESSING: (MessageStatus.PENDING,),
            MessageStatus.COMPLETED: (MessageStatus.PROCESSING,),
            MessageStatus.FAILED: (MessageStatus.PROCESSING,),
            MessageStatus.CANCELLED: _IN_PROGRESS,
        }[status]
        query = (
            update(Message)
            .where(
                Message.conversation_id == conversation_id, Message.id == message_id,
                Message.role == MessageRole.ASSISTANT, Message.deleted_at.is_(None),
                Message.status.in_(allowed),
            )
            .values(status=status, updated_at=func.now())
            .returning(*_MESSAGE_FIELDS)
        )
        with self.db.write() as conn:
            row = conn.execute(query).mappings().one_or_none()
            if row is None:
                return None
            saver = (
                self.checkpoints.bind(conn)
                if (
                    content is not None
                    or (status == MessageStatus.COMPLETED and (call_state is not None or handoff_record is not None))
                )
                else None
            )
            if content is not None and saver is not None:
                self.checkpoints.save(saver, conversation_id, message_id, content)
            if status == MessageStatus.COMPLETED:
                if call_state is not None and saver is not None:
                    self.checkpoints.save_call_state(saver, conversation_id, call_state.to_metadata())
                if handoff_record is not None and saver is not None:
                    self.checkpoints.save_handoff(saver, conversation_id, handoff_record.model_dump(mode='json'))
                self._touch_conversation(conn, conversation_id, topic=conversation_topic)
            return MessageResponse.model_validate(dict(row, content=content))
