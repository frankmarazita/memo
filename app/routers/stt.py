"""Speech-to-text endpoints: file upload and live streaming."""

from __future__ import annotations

import asyncio
import json

import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile, WebSocket, WebSocketDisconnect

from app import audio
from app.config import get_settings
from app.services import stt

router = APIRouter(prefix="/stt", tags=["stt"])


def upload_suffix(file: UploadFile) -> str:
    name = file.filename or ""
    return "." + name.rsplit(".", 1)[-1] if "." in name else ""


async def transcribe_upload(file: UploadFile) -> tuple[str, float]:
    """Decode and transcribe an upload. Returns (text, duration_seconds).

    Raises audio.AudioDecodeError if the file isn't decodable audio.
    """
    data = await file.read()
    pcm, rate = await asyncio.to_thread(audio.decode, data, upload_suffix(file))
    if not pcm.size:
        return "", 0.0
    text = await asyncio.to_thread(stt.transcribe_pcm, pcm, rate)
    return text, pcm.size / rate


@router.post("")
async def transcribe(file: UploadFile) -> dict:
    """Upload an audio file, get a transcript back."""
    try:
        text, _ = await transcribe_upload(file)
    except audio.AudioDecodeError as exc:
        raise HTTPException(400, "Could not decode the uploaded audio file.") from exc
    return {"text": text}


MIN_RATE, MAX_RATE = 8_000, 96_000


@router.websocket("/live")
async def transcribe_live(ws: WebSocket) -> None:
    """Live transcription.

    Protocol:
      - Optional first text frame ``{"sample_rate": 48000}`` (8-96 kHz,
        default 16 kHz).
      - Binary frames: mono PCM16 little-endian.
      - Server sends ``{"type": "partial", "text": ...}`` as the transcript
        grows. It's append-only: each partial extends the previous one.
      - Text ``"done"``: the server flushes the remaining audio, sends
        ``{"type": "final", "text": ...}`` and closes.
      - ``{"type": "error", "message": ...}`` precedes an abnormal close.
    """
    await ws.accept()
    rate = stt.STT_RATE
    transcriber: stt.LiveTranscriber | None = None
    samples, sent = 0, ""

    async def fail(code: int, message: str) -> None:
        await ws.send_json({"type": "error", "message": message})
        await ws.close(code=code)

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if (data := msg.get("bytes")) is not None:
                if len(data) % 2:
                    return await fail(1003, "frames must be PCM16")
                samples += len(data) // 2
                if samples > get_settings().stt_max_seconds * rate:
                    return await fail(1009, "stream too long")
                if transcriber is None:
                    transcriber = await asyncio.to_thread(stt.LiveTranscriber, rate)
                pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                text = await asyncio.to_thread(transcriber.feed, pcm)
                if text != sent:
                    await ws.send_json({"type": "partial", "text": text})
                    sent = text
            elif (text := msg.get("text")) == "done":
                final = await asyncio.to_thread(transcriber.finish) if transcriber else ""
                await ws.send_json({"type": "final", "text": final})
                return await ws.close()
            elif text and transcriber is None:
                try:
                    rate = int(json.loads(text)["sample_rate"])
                except (ValueError, KeyError, TypeError):
                    rate = 0
                if not MIN_RATE <= rate <= MAX_RATE:
                    return await fail(1003, "invalid sample_rate")
    except WebSocketDisconnect:
        pass
    finally:
        if transcriber is not None:
            transcriber.close()
