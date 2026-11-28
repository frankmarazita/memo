"""Text-to-speech endpoints: batch WAV + streaming WebSocket."""

from __future__ import annotations

import asyncio
from contextlib import aclosing

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from app.services import tts
from app.streaming import iterate_in_thread

router = APIRouter(prefix="/tts", tags=["tts"])


class SynthesizeRequest(BaseModel):
    text: str
    voice: str | None = None
    speed: float = 1.0


@router.post("")
def synthesize(req: SynthesizeRequest) -> Response:
    """Text in, full WAV clip out.

    Sync def so FastAPI runs it in a threadpool — the blocking synth then
    can't stall the event loop (matters on slow CPU-only hosts).
    """
    wav = tts.synthesize_wav(req.text, voice=req.voice, speed=req.speed)
    return Response(content=wav, media_type="audio/wav")


@router.websocket("/stream")
async def synthesize_stream(ws: WebSocket) -> None:
    """Send a JSON message {text, voice?, speed?}; receive binary PCM chunks.

    Generation runs in a worker thread so it never blocks the event loop.
    """
    await ws.accept()
    try:
        while True:
            req = await ws.receive_json()
            try:
                text, voice, speed = req["text"], req.get("voice"), float(req.get("speed", 1.0))
            except (KeyError, TypeError, ValueError, AttributeError):
                await ws.close(code=1003)
                return
            rate = await asyncio.to_thread(tts.sample_rate)
            await ws.send_json({"event": "start", "sample_rate": rate})
            chunks = iterate_in_thread(
                lambda: tts.synthesize_stream(text, voice=voice, speed=speed)
            )
            async with aclosing(chunks):
                async for chunk in chunks:
                    await ws.send_bytes(chunk.astype("float32").tobytes())
            await ws.send_json({"event": "end"})
    except WebSocketDisconnect:
        pass
