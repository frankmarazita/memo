"""Text-to-speech endpoints: batch WAV + streaming WebSocket."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from app.services import tts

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
    """Send a JSON message {text, voice}; receive binary PCM chunks."""
    await ws.accept()
    try:
        while True:
            req = await ws.receive_json()
            await ws.send_json({"event": "start", "sample_rate": tts.sample_rate()})
            speed = req.get("speed", 1.0)
            for chunk in tts.synthesize_stream(req["text"], voice=req.get("voice"), speed=speed):
                await ws.send_bytes(chunk.astype("float32").tobytes())
            await ws.send_json({"event": "end"})
    except WebSocketDisconnect:
        pass
    except KeyError:
        await ws.close(code=1003)
