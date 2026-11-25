"""OpenAI-compatible audio API: /v1/audio/transcriptions, /v1/audio/speech, /v1/models.

Lets OpenAI SDKs and tools use memo by pointing their base URL at it. The
`model` field is accepted but ignored (memo serves one STT and one TTS model).
OpenAI voice names (alloy, echo, ...) map to memo's default voice; Pocket TTS
voice names select that voice.
"""

from __future__ import annotations

import asyncio
import tempfile
from typing import Literal

import soundfile as sf
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from app import audio
from app.config import get_settings
from app.services import stt, tts

router = APIRouter(prefix="/v1", tags=["openai"])

TTS_MODEL_ID = "pocket-tts"
OPENAI_VOICES = {
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "nova",
    "onyx",
    "sage",
    "shimmer",
    "verse",
}
TRANSCRIPTION_FORMATS = {"json", "text", "verbose_json"}


def _error(message: str, param: str | None = None, status: int = 400) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": None,
            }
        },
    )


@router.get("/models")
def models() -> dict:
    ids = [get_settings().stt_model.rsplit("/", 1)[-1], TTS_MODEL_ID]
    return {
        "object": "list",
        "data": [{"id": i, "object": "model", "created": 0, "owned_by": "memo"} for i in ids],
    }


@router.post("/audio/transcriptions", response_model=None)
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: str | None = Form(None),
    prompt: str | None = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
) -> dict | Response:
    if response_format not in TRANSCRIPTION_FORMATS:
        return _error(
            f"response_format must be one of {sorted(TRANSCRIPTION_FORMATS)}", "response_format"
        )
    suffix = "." + (file.filename or "audio.wav").rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        try:
            duration = sf.info(tmp.name).duration
        except RuntimeError:
            return _error("Could not decode the uploaded audio file.", "file")
        text = await asyncio.to_thread(stt.transcribe_file, tmp.name)

    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "verbose_json":
        return {
            "task": "transcribe",
            "language": language,
            "duration": duration,
            "text": text,
            "segments": [],
        }
    return {"text": text}


class SpeechRequest(BaseModel):
    model: str = TTS_MODEL_ID
    input: str = Field(min_length=1, max_length=4096)
    voice: str = "alloy"
    response_format: Literal["mp3", "opus", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    instructions: str | None = None


@router.post("/audio/speech", response_model=None)
def speech(req: SpeechRequest) -> Response:
    """Sync def so FastAPI runs the blocking synthesis in its threadpool."""
    if req.voice in OPENAI_VOICES:
        voice = None
    elif req.voice in tts.voices():
        voice = req.voice
    else:
        return _error(f"Unknown voice '{req.voice}'. Available: {tts.voices()}", "voice")

    pcm = tts.synthesize_pcm(req.input, voice=voice, speed=req.speed)
    spec = audio.FORMATS[req.response_format]
    return Response(
        content=audio.encode(pcm, tts.sample_rate(), req.response_format),
        media_type=spec.media_type,
    )
