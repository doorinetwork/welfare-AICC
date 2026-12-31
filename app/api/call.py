"""Stream one authenticated call turn as JSON captions and mono PCM frames."""
import asyncio
import logging
import re
from array import array
from contextlib import aclosing, suppress
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Response, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from app.api.conversations import current_token, service
from app.api.messages import _require_open, message_service
from app.api.static_chat import StaticPrompt, chat_parts, static_conversation
from app.api.tts import _wait_pcm
from app.services.ack_agent import CALL_WAIT_TEXT

router = APIRouter()
logger = logging.getLogger('uvicorn.error')


# Match the worker's long-input limit. A period after a digit may still
# become a decimal point when the next token arrives.
SENTENCE_END = re.compile(r'(?<!\d)\.|(?<=\d)\.(?=\s)|[!?。！？…\n]')
MAX_PHRASE = 95


def split_speech(text: str, final: bool = False):
    """Queue complete sentences, retaining an unfinished sentence across deltas."""
    chunks = []
    while text := text.lstrip():
        boundary = SENTENCE_END.search(text, 0, MAX_PHRASE)
        if boundary:
            end = boundary.end()
        elif len(text) > MAX_PHRASE:
            prefix = text[:MAX_PHRASE + 1]
            end = prefix.rfind(', ', 0, MAX_PHRASE + 1) + 1
            if end < MAX_PHRASE // 2:
                end = prefix.rfind(' ')
            if end <= 0:
                end = MAX_PHRASE
        elif final:
            end = len(text)
        else:
            break
        chunk, text = text[:end].strip(), text[end:]
        if any(c.isalnum() for c in chunk):
            chunks.append(chunk)
    return chunks, text


def start_buffer(duration, elapsed, estimate):
    """Reserve the predicted shortfall when synthesis trails real time."""
    deficit = max(0.0, 1 - duration / max(elapsed, 0.001))
    return min(2.0, 0.30 + estimate * deficit)


async def smooth_phrase(frames, rate, chars=0):
    """Stream a single sentence, holding only its final 4 ms after startup."""
    samples = array('h')
    width = round(rate * 0.004)
    estimate = min(12.0, max(1.0, chars * 0.16))
    started = False
    first_at = None
    clock = asyncio.get_running_loop().time
    async for frame in frames:
        samples.frombytes(frame)
        if not started:
            now = clock()
            if first_at is None:
                first_at, first_size = now, len(samples)
            duration = (len(samples) - width) / rate
            if duration < 0.30:
                continue
            generated = (len(samples) - first_size) / rate
            if duration < start_buffer(generated, now - first_at, estimate):
                continue
            for i in range(width):
                samples[i] = round(samples[i] * i / (width - 1))
            started = True
        yield samples[:-width].tobytes()
        samples = samples[-width:]
    width = min(width, len(samples) if started else len(samples) // 2)
    for i in range(width):
        scale = i / max(1, width - 1)
        if not started:
            samples[i] = round(samples[i] * scale)
        samples[-1 - i] = round(samples[-1 - i] * scale)
    if samples:
        yield samples.tobytes()


async def stream_call(socket, events, messages, conversation_id):
    queue = asyncio.Queue()
    message_id = None
    final_handoff = None
    answer = pending = ''
    send_lock = asyncio.Lock()

    async def send(data, pcm=None):
        async with send_lock:
            await socket.send_json(data)
            if pcm is not None:
                await socket.send_bytes(pcm)

    async def speak():
        state = socket.app.state
        try:
            while (item := await queue.get()) is not None:
                text, ack = item
                async with state.speech_worker.stream(text, None, True) as (rate, frames):
                    header = {'rate': rate, 'ack': ack}
                    async for pcm in smooth_phrase(frames, rate, len(text)):
                        async with send_lock:
                            if header:
                                await socket.send_json(header)
                                header = None
                            await socket.send_bytes(pcm)
        except (WebSocketDisconnect, OSError):
            raise
        except Exception as exc:
            logger.warning('통화 음성 합성 실패 type=%s', type(exc).__name__)
            await send({'audio_error': True})

    audio = asyncio.create_task(speak())
    try:
        async with aclosing(chat_parts(events, call_mode=True)) as parts:
            async for part in parts:
                if not part:
                    continue
                if 'message_id' in part:
                    message_id = UUID(part['message_id'])
                final = bool(part.get('done'))
                if final and 'handoff' in part:
                    final_handoff = part['handoff']
                if final or 'error' in part:
                    message_id = None
                await send(part)
                if 'error' in part:
                    return
                delta = part.get('message', {}).get('content', '')
                if part.get('pre_response'):
                    if delta.strip() == CALL_WAIT_TEXT:
                        cached = await asyncio.to_thread(_wait_pcm, socket.app.state.prompt_dir)
                        if cached:
                            rate, pcm = cached
                            await send({'rate': rate, 'wait': True}, pcm)
                            continue
                    # Cache miss: synthesize the fixed prompt before the first answer.
                    queue.put_nowait((delta.strip(), True))
                    continue
                if final and part['answer'].startswith(answer):
                    delta = part['answer'][len(answer):]
                answer += delta
                chunks, pending = split_speech(pending + delta, final=final)
                for chunk in chunks:
                    queue.put_nowait((chunk, False))
        queue.put_nowait(None)
        await audio
        finished_event = {'finished': True}
        if final_handoff is not None:
            finished_event['handoff'] = final_handoff
        await send(finished_event)
    finally:
        audio.cancel()
        await asyncio.gather(audio, return_exceptions=True)
        if message_id:
            with suppress(Exception):
                await messages.cancel(conversation_id, message_id)


def authorize(socket, thread_id):
    token = current_token(socket, Response())
    conversation = static_conversation(thread_id, token, service(socket))
    _require_open(conversation)
    return token, conversation.id, message_service(socket)


@router.websocket('/call/stream')
async def call(socket: WebSocket):
    origin = urlsplit(socket.headers.get('origin', ''))
    if origin.scheme not in ('http', 'https') or origin.netloc != socket.headers.get('host'):
        await socket.close(code=1008)
        return
    await socket.accept()
    try:
        data = await asyncio.wait_for(socket.receive_json(), 10)
        prompt = StaticPrompt.model_validate(data)
        token, cid, messages = await run_in_threadpool(authorize, socket, data['thread_id'])
        events = await messages.stream(cid, token, content=prompt.message, call_mode=True)
        output = asyncio.create_task(stream_call(socket, events, messages, cid))
        disconnect = asyncio.create_task(socket.receive())
        try:
            await asyncio.wait((output, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if output.done():
                await output
                await socket.close()
        finally:
            for task in (output, disconnect):
                task.cancel()
            await asyncio.gather(output, disconnect, return_exceptions=True)
    except (WebSocketDisconnect, OSError):
        return
    except Exception as exc:
        logger.warning('통화 스트림 오류 type=%s', type(exc).__name__)
        with suppress(WebSocketDisconnect, RuntimeError, OSError):
            await socket.close(code=1011)
