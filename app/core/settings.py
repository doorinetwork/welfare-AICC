"""환경변수는 서버에서만 읽는다. 실제 키는 출력하지 않는다."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy.engine import make_url
from app.services.errors import ServiceError

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLM_MODEL = "qwen3.5:9b-q4_K_M"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_NUM_CTX = 4096
DEFAULT_OLLAMA_KEEP_ALIVE = -1
DEFAULT_MAX_CONVERSATION_MESSAGES = 200
DEFAULT_STT_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
DEFAULT_ACK_MODEL = ""
DEFAULT_ACK_TIMEOUT_SECONDS = 1.5
DEFAULT_P4_TIMEOUT_SECONDS = 8.0
DEFAULT_ENABLE_TTS_WARMUP = False
DEFAULT_ENABLE_STT_WARMUP = False
DEFAULT_TTS_GAIN_DB = 0.0
DEFAULT_TTS_INFERENCE_TIMESTEPS = 4
DEFAULT_TTS_CFG_VALUE = 2.2


@dataclass(frozen=True)
class VoiceSettings:
    stt_model: str = DEFAULT_STT_MODEL
    ack_model: str = DEFAULT_ACK_MODEL
    ack_timeout_seconds: float = DEFAULT_ACK_TIMEOUT_SECONDS
    enable_tts_warmup: bool = DEFAULT_ENABLE_TTS_WARMUP
    tts_gain_db: float = DEFAULT_TTS_GAIN_DB
    tts_inference_timesteps: int = DEFAULT_TTS_INFERENCE_TIMESTEPS
    tts_cfg_value: float = DEFAULT_TTS_CFG_VALUE
    enable_rag_warmup: bool = False
    enable_p4_warmup: bool = False
    enable_stt_warmup: bool = DEFAULT_ENABLE_STT_WARMUP

    def validate(self) -> VoiceSettings:
        if (not self.stt_model
            or not 0.2 <= self.ack_timeout_seconds <= 10
            or not -24.0 <= self.tts_gain_db <= 24.0
            or not 1 <= self.tts_inference_timesteps <= 32
            or not 0.5 <= self.tts_cfg_value <= 10.0):
            raise ServiceError('CONFIG_INVALID')
        return self

    def to_tts_worker_env(self) -> dict[str, str]:
        return {
            'TTS_GAIN_DB': str(self.tts_gain_db),
            'TTS_INFERENCE_TIMESTEPS': str(self.tts_inference_timesteps),
            'TTS_CFG_VALUE': str(self.tts_cfg_value),
        }


def load_voice_settings() -> VoiceSettings:
    """음성(STT·TTS·선응답) 설정을 단일 진입점에서 읽고 검증한다."""
    load_dotenv(ROOT / '.env', override=False)
    default_warmup = 'true' if DEFAULT_ENABLE_TTS_WARMUP else 'false'
    try:
        return VoiceSettings(
            stt_model=os.getenv('STT_MODEL', DEFAULT_STT_MODEL).strip() or DEFAULT_STT_MODEL,
            ack_model=os.getenv('ACK_MODEL', DEFAULT_ACK_MODEL).strip(),
            ack_timeout_seconds=float(os.getenv('ACK_TIMEOUT_SECONDS', str(DEFAULT_ACK_TIMEOUT_SECONDS))),
            enable_tts_warmup=os.getenv('ENABLE_TTS_WARMUP', default_warmup).strip().lower() == 'true',
            enable_rag_warmup=os.getenv(
                'ENABLE_RAG_WARMUP', os.getenv('ENABLE_TTS_WARMUP', default_warmup)
            ).strip().lower() == 'true',
            enable_p4_warmup=os.getenv(
                'ENABLE_P4_WARMUP', os.getenv('ENABLE_TTS_WARMUP', default_warmup)
            ).strip().lower() == 'true',
            enable_stt_warmup=os.getenv('ENABLE_STT_WARMUP', 'false').strip().lower() == 'true',
            tts_gain_db=float(os.getenv('TTS_GAIN_DB', str(DEFAULT_TTS_GAIN_DB)) or DEFAULT_TTS_GAIN_DB),
            tts_inference_timesteps=int(
                os.getenv('TTS_INFERENCE_TIMESTEPS', str(DEFAULT_TTS_INFERENCE_TIMESTEPS))
                or DEFAULT_TTS_INFERENCE_TIMESTEPS
            ),
            tts_cfg_value=float(os.getenv('TTS_CFG_VALUE', str(DEFAULT_TTS_CFG_VALUE)) or DEFAULT_TTS_CFG_VALUE),
        ).validate()
    except (ValueError, TypeError):
        raise ServiceError('CONFIG_INVALID') from None


@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)
    llm_model: str = DEFAULT_LLM_MODEL
    ollama_base_url: str = field(default=DEFAULT_OLLAMA_BASE_URL, repr=False)
    ollama_num_ctx: int = DEFAULT_OLLAMA_NUM_CTX
    ollama_keep_alive: int = DEFAULT_OLLAMA_KEEP_ALIVE
    enable_fast_classifier: bool = False
    max_conversation_messages: int = DEFAULT_MAX_CONVERSATION_MESSAGES
    max_tool_calls: int = 4
    max_model_calls: int = 14
    llm_timeout_seconds: float = 30
    p4_timeout_seconds: float = DEFAULT_P4_TIMEOUT_SECONDS
    db_timeout_ms: int = 10000
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    embedding_model: str = ''
    rag_search_debug: bool = False
    rag_search_debug_payloads: bool = False
    rag_search_mode: str = 'hybrid'
    reranker_model: str = ''
    rerank_batch_size: int = 2
    rerank_max_length: int = 512
    langgraph_aes_key: str = field(default='', repr=False)
    operator_api_key: str = field(default='', repr=False)

    @property
    def llm_configured(self) -> bool:
        return bool(self.ollama_base_url and self.llm_model)

    def validate(self) -> Settings:
        try:
            url = make_url(self.database_url)
            if url.drivername != 'postgresql+psycopg' or not url.database:
                raise ValueError()
        except Exception:
            raise ServiceError('DB_UNAVAILABLE') from None
        if (not 512 <= self.ollama_num_ctx <= 131072
            or self.ollama_keep_alive < -1
            or not 10 <= self.max_conversation_messages <= 2000
            or not 1 <= self.max_tool_calls <= 12
            or not 2 <= self.max_model_calls <= 40
            or not 1 <= self.llm_timeout_seconds <= 120
            or not 1 <= self.p4_timeout_seconds <= 120
            or not 1000 <= self.db_timeout_ms <= 60000
            or self.rag_search_mode not in ('hybrid', 'bm25', 'embedding', 'none')
            or not 1 <= self.rerank_batch_size <= 64
            or not 4 <= self.rerank_max_length <= 4096
            or (self.rag_search_mode == 'embedding' and not self.embedding_model)):
            raise ServiceError('CONFIG_INVALID')
        self.voice.validate()
        return self


def load_settings() -> Settings:
    load_dotenv(ROOT / '.env', override=False)
    os.environ['LANGSMITH_TRACING'] = 'false'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    try:
        return Settings(
            database_url=os.getenv('DATABASE_URL', ''),
            langgraph_aes_key=os.getenv('LANGGRAPH_AES_KEY', ''),
            operator_api_key=os.getenv('OPERATOR_API_KEY', '').strip(),
            llm_model=os.getenv('LLM_MODEL', DEFAULT_LLM_MODEL).strip(),
            ollama_base_url=os.getenv('OLLAMA_BASE_URL', DEFAULT_OLLAMA_BASE_URL).strip(),
            ollama_num_ctx=int(os.getenv('OLLAMA_NUM_CTX', str(DEFAULT_OLLAMA_NUM_CTX))),
            ollama_keep_alive=int(os.getenv('OLLAMA_KEEP_ALIVE', str(DEFAULT_OLLAMA_KEEP_ALIVE))),
            enable_fast_classifier=os.getenv('ENABLE_FAST_CLASSIFIER', 'false').strip().lower() == 'true',
            max_conversation_messages=int(os.getenv('MAX_CONVERSATION_MESSAGES', str(DEFAULT_MAX_CONVERSATION_MESSAGES))),
            max_tool_calls=int(os.getenv('MAX_TOOL_CALLS', '4')),
            max_model_calls=int(os.getenv('MAX_MODEL_CALLS', '14')),
            llm_timeout_seconds=float(os.getenv('LLM_TIMEOUT_SECONDS', '30')),
            p4_timeout_seconds=float(os.getenv('P4_TIMEOUT_SECONDS', str(DEFAULT_P4_TIMEOUT_SECONDS))),
            db_timeout_ms=int(os.getenv('DB_TIMEOUT_MS', '10000')),
            voice=load_voice_settings(),
            embedding_model=os.getenv('EMBEDDING_MODEL', '').strip(),
            rag_search_debug=os.getenv('RAG_SEARCH_DEBUG', 'false').strip().lower() == 'true',
            rag_search_debug_payloads=os.getenv('RAG_SEARCH_DEBUG_PAYLOADS', 'false').strip().lower() == 'true',
            rag_search_mode=os.getenv('RAG_SEARCH_MODE', 'hybrid').strip().lower(),
            reranker_model=os.getenv('RERANKER_MODEL', '').strip(),
            rerank_batch_size=int(os.getenv('RERANK_BATCH_SIZE', '2')),
            rerank_max_length=int(os.getenv('RERANK_MAX_LENGTH', '512')),
        ).validate()
    except (ValueError, TypeError):
        raise ServiceError('CONFIG_INVALID') from None
