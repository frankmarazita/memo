"""Wyoming protocol server so Home Assistant Assist can use memo for STT and TTS.

Runs alongside the HTTP API in the same process (started from the FastAPI
lifespan) and calls the same model services directly.
"""

from __future__ import annotations

import asyncio
import logging
from functools import partial

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

from app import audio
from app.config import get_settings
from app.services import stt, tts

log = logging.getLogger(__name__)

STT_RATE = 16_000
TTS_CHUNK_SAMPLES = 4096

# European languages supported by Parakeet TDT 0.6B v3.
STT_LANGUAGES = [
    "bg",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "es",
    "et",
    "fi",
    "fr",
    "hr",
    "hu",
    "it",
    "lt",
    "lv",
    "mt",
    "nl",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sl",
    "sv",
    "uk",
]


def build_info() -> Info:
    settings = get_settings()
    return Info(
        asr=[
            AsrProgram(
                name="memo",
                description="memo speech-to-text",
                attribution=Attribution(
                    name="NVIDIA Parakeet", url="https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3"
                ),
                installed=True,
                version=None,
                models=[
                    AsrModel(
                        name=settings.stt_model,
                        description="Parakeet TDT 0.6B v3",
                        attribution=Attribution(
                            name="NVIDIA", url="https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3"
                        ),
                        installed=True,
                        version=None,
                        languages=STT_LANGUAGES,
                    )
                ],
            )
        ],
        tts=[
            TtsProgram(
                name="memo",
                description="memo text-to-speech",
                attribution=Attribution(
                    name="Kyutai Pocket TTS", url="https://github.com/kyutai-labs/pocket-tts"
                ),
                installed=True,
                version=None,
                voices=[
                    TtsVoice(
                        name=name,
                        description=name,
                        attribution=Attribution(
                            name="Kyutai", url="https://github.com/kyutai-labs/pocket-tts"
                        ),
                        installed=True,
                        version=None,
                        languages=["en"],
                    )
                    for name in tts.voices()
                ],
            )
        ],
    )


class MemoEventHandler(AsyncEventHandler):
    def __init__(self, info: Info, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.info = info
        self.converter = AudioChunkConverter(rate=STT_RATE, width=2, channels=1)
        self.audio = bytearray()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
            return True

        if Transcribe.is_type(event.type) or AudioStart.is_type(event.type):
            self.audio.clear()
            return True

        if AudioChunk.is_type(event.type):
            chunk = self.converter.convert(AudioChunk.from_event(event))
            self.audio.extend(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            pcm = np.frombuffer(bytes(self.audio), dtype="<i2").astype(np.float32) / 32768.0
            self.audio.clear()
            text = await asyncio.to_thread(stt.transcribe_pcm, pcm, STT_RATE) if pcm.size else ""
            await self.write_event(Transcript(text=text).event())
            return False

        if Synthesize.is_type(event.type):
            request = Synthesize.from_event(event)
            voice = (
                request.voice.name if request.voice and request.voice.name in tts.voices() else None
            )
            pcm = await asyncio.to_thread(tts.synthesize_pcm, request.text, voice)
            await self._write_audio(audio.to_int16(pcm).tobytes(), tts.sample_rate())
            return True

        return True

    async def _write_audio(self, data: bytes, rate: int) -> None:
        await self.write_event(AudioStart(rate=rate, width=2, channels=1).event())
        step = TTS_CHUNK_SAMPLES * 2
        for offset in range(0, len(data), step):
            chunk = AudioChunk(rate=rate, width=2, channels=1, audio=data[offset : offset + step])
            await self.write_event(chunk.event())
        await self.write_event(AudioStop().event())


async def start(host: str, port: int) -> AsyncServer:
    """Start serving without blocking.

    Uses start() rather than run(): run() installs its own SIGTERM handler on
    the event loop, replacing uvicorn's, so the process would ignore SIGTERM.
    """
    server = AsyncServer.from_uri(f"tcp://{host}:{port}")
    await server.start(partial(MemoEventHandler, build_info()))
    log.info("Wyoming server listening on %s:%s", host, port)
    return server
