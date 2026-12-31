"""python -m app.main 또는 uvicorn app.main:app."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.api.conversations import router as conversation_router
from app.api.messages import router as message_router
from app.api.operator import router as operator_router
from app.api.sessions import router as session_router
from app.api.static_chat import router as static_chat_router
from app.api.call import router as call_router
from app.api.tts import router as tts_router
from app.api.voice import SAMPLE_RATE, SPEECH_SECONDS, router as voice_router
from app.core.preflight import HealthStatus
from app.core.settings import load_voice_settings
from app.services.ack_agent import CALL_WAIT_TEXT
from app.services.errors import ServiceError, log_request_error
from app.services.transcription import warm_transcription
from app.services.tts import (
    GREETING_TEXT, SpeechWorker, cached_greeting, prepare_greeting_audio, prepare_windows_greeting,
)

if TYPE_CHECKING:
    from app.core.runtime import Runtime


class ChatbotApp(FastAPI):
    get_runtime: Callable[[], Runtime]


def _create_runtime() -> Runtime:
    from app.core.runtime import Runtime

    return Runtime()


def create_app(runtime_factory: Callable[[], Runtime] | None = None, *, serve_static: bool = True) -> ChatbotApp:
    factory = _create_runtime if runtime_factory is None else runtime_factory
    holder: dict[str, Runtime] = {}
    lock = Lock()
    speech_worker = SpeechWorker()
    directory = Path(__file__).resolve().parent
    static_dir = directory / 'static'
    greeting_dir = static_dir / 'audio'
    prompts = (GREETING_TEXT, CALL_WAIT_TEXT) if serve_static else (CALL_WAIT_TEXT,)

    async def prepare_voice() -> None:
        for text in prompts:
            if not await prepare_greeting_audio(speech_worker, greeting_dir, text):
                for line in prompts:
                    if not cached_greeting(greeting_dir, line):
                        await asyncio.to_thread(prepare_windows_greeting, greeting_dir, line)
                break
        await speech_worker.warmup()

    def prepare_search() -> None:
        from app.schemas.intent import WelfareSlots

        logger = logging.getLogger('uvicorn.error')
        try:
            service = get_runtime().welfares
            if service.hybrid is not None:
                hits = service.hybrid.search(
                    WelfareSlots(query_keywords=['기초연금']), query='기초연금 신청 방법',
                    limit=3, expansions=(),
                )
                if hits is None:
                    logger.warning('하이브리드 검색 예열을 완료하지 못했습니다.')
                else:
                    logger.info('검색 예열 완료 결과=%d', len(hits))
        except Exception:
            logger.exception('검색 예열 실패. 다음 검색에서 다시 시도합니다.')

    async def prepare_transcription() -> None:
        try:
            await asyncio.to_thread(warm_transcription)
        except Exception as exc:
            logging.getLogger('uvicorn.error').warning('음성 인식 예열 실패 type=%s', type(exc).__name__)

    async def prepare_p4() -> None:
        logger = logging.getLogger('uvicorn.error')
        try:
            runtime = get_runtime()
            elapsed_ms = await runtime.agent.intent_service.awarmup()
            logger.info('P4 모델 예열 완료 elapsed_ms=%.1f', elapsed_ms)
        except Exception as exc:
            logger.warning('P4 모델 예열 실패 type=%s', type(exc).__name__)

    def get_runtime() -> Runtime:
        with lock:
            if 'runtime' not in holder:
                holder['runtime'] = factory()
            return holder['runtime']

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = load_voice_settings()
        warmups = []
        if settings.enable_tts_warmup:
            if speech_worker.is_available():
                await prepare_voice()
            else:
                logging.getLogger('uvicorn.error').warning(
                    'TTS 워커 환경이 없습니다. 고정 안내만 캐시 또는 Windows 음성으로 제공합니다. docs/voice_setup_guide.md 참고'
                )
                for text in prompts:
                    if not cached_greeting(greeting_dir, text):
                        await asyncio.to_thread(prepare_windows_greeting, greeting_dir, text)
        if settings.enable_rag_warmup:
            await asyncio.to_thread(prepare_search)
        if settings.enable_p4_warmup:
            warmups.append(asyncio.create_task(prepare_p4()))
        if settings.enable_stt_warmup:
            warmups.append(asyncio.create_task(prepare_transcription()))
        try:
            yield
        finally:
            for warmup in warmups:
                warmup.cancel()
            await asyncio.gather(*warmups, return_exceptions=True)
            try:
                if 'runtime' in holder:
                    runtime = holder.pop('runtime')
                    try:
                        if messages := getattr(runtime, 'messages', None):
                            await messages.shutdown()
                    finally:
                        runtime.close()
            finally:
                speech_worker.close()

    app = ChatbotApp(title='Chatbot', version='1.3', lifespan=lifespan)
    app.get_runtime = get_runtime
    app.state.get_runtime = get_runtime
    app.state.speech_worker = speech_worker
    app.state.prompt_dir = greeting_dir
    app.include_router(session_router)
    app.include_router(conversation_router)
    app.include_router(message_router)
    app.include_router(operator_router)
    app.include_router(tts_router)
    app.include_router(voice_router)
    app.include_router(static_chat_router)
    app.include_router(call_router)

    @app.exception_handler(ServiceError)
    async def known(request,exc):
        log_request_error(request, exc, exc.http_status)
        return JSONResponse(status_code=exc.http_status,content=exc.envelope())
    @app.exception_handler(RequestValidationError)
    async def invalid(request,exc):
        log_request_error(request, exc, 422)
        return JSONResponse(status_code=422,content=ServiceError('VALIDATION_ERROR').envelope())
    @app.exception_handler(ResponseValidationError)
    async def invalid_response(request,exc):
        log_request_error(request, exc, 500)
        return JSONResponse(status_code=500,content=ServiceError('OUTPUT_CONTRACT_ERROR','response_schema').envelope())
    @app.middleware('http')
    async def safe_unexpected_error(request,call_next):
        # 일반 Exception 처리기만으로는 ASGI 서버가 원본 traceback을 기록할 수 있다.
        # 현재의 비스트리밍 HTTP API에서는 여기에서 예외를 종료하고 안전한 종류만 기록한다.
        try:
            return await call_next(request)
        except Exception as exc:
            log_request_error(request, exc, 500)
            return JSONResponse(status_code=500,content=ServiceError('INTERNAL_ERROR','internal_error').envelope())
    @app.get('/health', response_model=None)
    def health() -> HealthStatus:
        return app.get_runtime().health()
    if serve_static and (directory / 'templates' / 'index.html').is_file():
        templates = Jinja2Templates(directory=directory / 'templates')
        app.mount('/static', StaticFiles(directory=static_dir), name='static')

        @app.get('/', include_in_schema=False)
        def index(request: Request):
            return templates.TemplateResponse(request, 'index.html', {
                'version': app.version,
                'call_greeting': GREETING_TEXT,
                'speech_config': {
                    'sampleRate': SAMPLE_RATE, 'maxSeconds': SPEECH_SECONDS,
                    'silenceMs': 420, 'minSpeechMs': 200, 'preSpeechMs': 240,
                    'chunkChars': 100, 'waitText': CALL_WAIT_TEXT,
                },
            })

        def prompt_audio(text: str) -> Response:
            headers = {'Cache-Control': 'no-store'}
            path = cached_greeting(greeting_dir, text)
            if path is not None:
                return FileResponse(path, media_type='audio/wav', headers=headers)
            return Response(status_code=204, headers=headers)

        @app.get('/greeting.wav', include_in_schema=False)
        def greeting() -> Response:
            return prompt_audio(GREETING_TEXT)

        @app.get('/wait.wav', include_in_schema=False)
        def wait_audio() -> Response:
            return prompt_audio(CALL_WAIT_TEXT)

    return app


app = create_app()


def main() -> None:
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000,access_log=False)


if __name__ == '__main__':
    main()
