"""Speech-to-text endpoints: batch file upload and streaming WebSockets."""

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


@router.websocket("/stream")
async def transcribe_stream(ws: WebSocket) -> None:
    """Stream mic audio and get live transcripts.

    Protocol:
      - Optional first text frame: JSON ``{"sample_rate": 48000}`` so the
        server interprets the incoming PCM correctly (browser mic is usually
        48kHz, not the server default). Falls back to the configured rate.
      - Binary frames: mono float32 PCM.
      - Text ``"partial"``: transcribe everything received so far and reply
        ``{"text": ..., "final": false}`` WITHOUT clearing — cumulative, so
        words are never split at a chunk boundary.
      - Text ``"done"``: final transcript ``{"text": ..., "final": true}``,
        then close.

    Still a buffer-and-transcribe design (not a true streaming decoder):
    each partial re-transcribes the whole buffer, so the buffer is capped at
    ``stt_stream_max_seconds`` and partials with no new audio reuse the last
    result.
    """
    settings = get_settings()
    sample_rate = settings.sample_rate
    await ws.accept()
    buffer: list[np.ndarray] = []
    samples = 0
    last_samples, last_text = 0, ""
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if (data := msg.get("bytes")) is not None:
                if len(data) % 4:
                    await ws.close(code=1003, reason="PCM frames must be float32")
                    return
                frame = np.frombuffer(data, dtype=np.float32)
                samples += frame.size
                if samples > settings.stt_stream_max_seconds * sample_rate:
                    await ws.send_json({"error": "stream too long"})
                    await ws.close(code=1009)
                    return
                buffer.append(frame)
            elif (text := msg.get("text")) is not None:
                if text.startswith("{"):
                    try:
                        sample_rate = int(json.loads(text)["sample_rate"])
                    except (ValueError, KeyError, TypeError):
                        sample_rate = 0
                    if sample_rate <= 0:
                        await ws.close(code=1003, reason="invalid sample_rate")
                        return
                    continue
                if text in ("partial", "flush", "done"):
                    if samples != last_samples:
                        pcm = np.concatenate(buffer)
                        buffer = [pcm]
                        last_text = await asyncio.to_thread(stt.transcribe_pcm, pcm, sample_rate)
                        last_samples = samples
                    await ws.send_json({"text": last_text, "final": text == "done"})
                    if text == "done":
                        break
    except WebSocketDisconnect:
        pass


@router.websocket("/live")
async def transcribe_live(ws: WebSocket) -> None:
    """Live transcription with a cache-aware streaming model.

    Protocol:
      - Binary frames: mono PCM16 little-endian at 16 kHz.
      - Server sends ``{"type": "partial", "text": ...}`` whenever the
        transcript changes. Every word before the last is final; the last
        word may still grow (e.g. "feel" -> "feeling.").
      - Text ``"done"``: the server flushes the remaining audio, sends
        ``{"type": "final", "text": ...}`` and closes.
      - ``{"type": "error", "message": ...}`` precedes an abnormal close.
    """
    settings = get_settings()
    max_samples = settings.stt_stream_max_seconds * stt.STT_RATE
    await ws.accept()
    try:
        transcriber = await asyncio.to_thread(stt.live_transcriber)
        if transcriber is None:
            await ws.send_json({"type": "error", "message": "model doesn't support live"})
            await ws.close(code=1011)
            return
        samples, sent = 0, ""
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if (data := msg.get("bytes")) is not None:
                if len(data) % 2:
                    await ws.close(code=1003, reason="frames must be PCM16")
                    return
                samples += len(data) // 2
                if samples > max_samples:
                    await ws.send_json({"type": "error", "message": "stream too long"})
                    await ws.close(code=1009)
                    return
                pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                text = await asyncio.to_thread(transcriber.feed, pcm)
                if text != sent:
                    await ws.send_json({"type": "partial", "text": text})
                    sent = text
            elif msg.get("text") == "done":
                text = await asyncio.to_thread(transcriber.finish)
                await ws.send_json({"type": "final", "text": text})
                await ws.close()
                return
    except WebSocketDisconnect:
        pass
