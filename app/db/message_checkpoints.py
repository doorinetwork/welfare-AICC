from typing import Any
from uuid import UUID

from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from sqlalchemy import Connection

from app.services.errors import ServiceError


class MessageCheckpoints:
    def __init__(self, key: str) -> None:
        self.key = key

    def bind(self, conn: Connection) -> PostgresSaver:
        try:
            key = self.key.encode()
            if len(key) not in (16, 24, 32):
                raise ValueError()
        except ValueError:
            raise ServiceError('CONFIG_INVALID', 'message_checkpoint_key_invalid') from None
        # Use the same transaction as the message metadata.
        return PostgresSaver(
            conn.connection.driver_connection,
            serde=EncryptedSerializer.from_pycryptodome_aes(key=key),
        )

    @staticmethod
    def _config(conversation_id: UUID, message_id: UUID) -> dict:
        return {'configurable': {
            'thread_id': f'messages:{conversation_id}',
            'checkpoint_ns': str(message_id),
        }}

    @staticmethod
    def _call_state_config(conversation_id: UUID) -> dict:
        return {'configurable': {
            'thread_id': f'call_state:{conversation_id}',
            'checkpoint_ns': 'current',
        }}

    @staticmethod
    def _handoff_config(conversation_id: UUID) -> dict:
        return {'configurable': {
            'thread_id': f'handoff:{conversation_id}',
            'checkpoint_ns': 'latest',
        }}

    def _put_encrypted(
        self, saver: PostgresSaver, config: dict, channel: str, payload: dict[str, Any],
    ) -> None:
        checkpoint = empty_checkpoint()
        # PostgresSaver inlines strings in JSONB. A mapping goes through the encrypted serializer.
        checkpoint['channel_values'] = {channel: payload}
        checkpoint['channel_versions'] = {channel: checkpoint['id']}
        saver.put(config, checkpoint, {}, checkpoint['channel_versions'])

    def _get_encrypted(
        self, saver: PostgresSaver, config: dict, channel: str,
    ) -> dict[str, Any] | None:
        try:
            checkpoint = saver.get(config)
        except ValueError:
            raise ServiceError('DB_UNAVAILABLE', 'message_checkpoint_decryption_failed') from None
        if checkpoint is None:
            return None
        value = checkpoint.get('channel_values', {}).get(channel)
        return value if isinstance(value, dict) else None

    def save(
        self, saver: PostgresSaver, conversation_id: UUID, message_id: UUID, content: str,
    ) -> None:
        self._put_encrypted(
            saver, self._config(conversation_id, message_id), 'message', {'content': content},
        )

    def load(self, saver: PostgresSaver, conversation_id: UUID, message_id: UUID) -> str | None:
        payload = self._get_encrypted(saver, self._config(conversation_id, message_id), 'message')
        if payload is None:
            return None
        return payload['content']

    def save_call_state(
        self, saver: PostgresSaver, conversation_id: UUID, state: dict[str, Any],
    ) -> None:
        self._put_encrypted(saver, self._call_state_config(conversation_id), 'call_state', state)

    def load_call_state(self, saver: PostgresSaver, conversation_id: UUID) -> dict[str, Any] | None:
        return self._get_encrypted(saver, self._call_state_config(conversation_id), 'call_state')

    def save_handoff(
        self, saver: PostgresSaver, conversation_id: UUID, record: dict[str, Any],
    ) -> None:
        self._put_encrypted(saver, self._handoff_config(conversation_id), 'handoff', record)

    def load_handoff(self, saver: PostgresSaver, conversation_id: UUID) -> dict[str, Any] | None:
        return self._get_encrypted(saver, self._handoff_config(conversation_id), 'handoff')
