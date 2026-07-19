"""Speech-to-text endpoints: batch file upload + streaming WebSocket."""

from __future__ import annotations

import asyncio
import json
import tempfile

import numpy as np
from fastapi import APIRouter, UploadFile, WebSocket, WebSocketDisconnect

from app.config import get_settings
from app.services import stt

router = APIRouter(prefix="/stt", tags=["stt"])


@router.post("")
async def transcribe(file: UploadFile) -> dict:
    """Upload an audio file, get a transcript back."""
    suffix = "." + (file.filename or "audio.wav").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        # Run blocking inference off the event loop so it can't freeze the server.
        text = await asyncio.to_thread(stt.transcribe_file, tmp.name)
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

    Still a buffer-and-transcribe design (not a true streaming decoder), but
    re-transcribing the whole buffer keeps partial results coherent.
    """
    settings = get_settings()
    sample_rate = settings.sample_rate
    await ws.accept()
    buffer: list[np.ndarray] = []
    try:
        while True:
            msg = await ws.receive()
            if (data := msg.get("bytes")) is not None:
                buffer.append(np.frombuffer(data, dtype=np.float32))
            elif (text := msg.get("text")) is not None:
                if text.startswith("{"):
                    sample_rate = int(json.loads(text).get("sample_rate", sample_rate))
                    continue
                if text in ("partial", "flush", "done"):
                    if buffer:
                        pcm = np.concatenate(buffer)
                        # Off the event loop so slow (CPU) STT can't freeze the server.
                        result = await asyncio.to_thread(stt.transcribe_pcm, pcm, sample_rate)
                    else:
                        result = ""
                    await ws.send_json({"text": result, "final": text == "done"})
                    if text == "done":
                        break
    except WebSocketDisconnect:
        pass
